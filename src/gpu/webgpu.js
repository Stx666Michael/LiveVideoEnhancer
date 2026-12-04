// WebGPU backend: Metal on macOS / Apple Silicon, D3D12 on Windows.
// Zero-copy video import (importExternalTexture), fp16 math when the GPU
// supports 'shader-f16', optional GPU timing via 'timestamp-query', and true
// HDR output through an extended-range rgba16float canvas.
(() => {
  const VU = (globalThis.__VU ||= {});

  class WebGPUBackend {
    static async create(canvas) {
      if (!navigator.gpu) throw new Error('WebGPU not available');
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('No WebGPU adapter');
      const requiredFeatures = ['shader-f16', 'timestamp-query'].filter((f) => adapter.features.has(f));
      const device = await adapter.requestDevice({ requiredFeatures });
      const ctx = canvas.getContext('webgpu');
      if (!ctx) {
        device.destroy();
        throw new Error('Could not get a webgpu canvas context');
      }
      return new WebGPUBackend(canvas, device, ctx);
    }

    constructor(canvas, device, ctx) {
      this.name = 'WebGPU';
      this.canvas = canvas;
      this.device = device;
      this.ctx = ctx;
      this.f16 = device.features.has('shader-f16');
      this.ts = device.features.has('timestamp-query');
      this.preferred = navigator.gpu.getPreferredCanvasFormat();
      this.lost = false;
      this.gpuMs = null;
      this.onLost = null;
      this.pipes = new Map();
      this.tex = {};
      this.views = {};
      this.bgs = {};
      this.u = new Float32Array(16);

      device.lost.then((info) => {
        if (this.destroyed) return;
        this.lost = true;
        console.warn('[VU] WebGPU device lost:', info.message);
        this.onLost?.();
      });
      device.addEventListener('uncapturederror', (e) => console.warn('[VU] WebGPU error:', e.error.message));

      this.sampler = device.createSampler({
        magFilter: 'linear', minFilter: 'linear',
        addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
      });
      this.ubuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

      const F = GPUShaderStage.FRAGMENT;
      const samp = (binding) => ({ binding, visibility: F, sampler: {} });
      const tex = (binding) => ({ binding, visibility: F, texture: { sampleType: 'float' } });
      const buf = (binding) => ({ binding, visibility: F, buffer: {} });
      const bgl = (entries) => device.createBindGroupLayout({ entries });
      this.bgl = {
        pre: bgl([samp(0), { binding: 1, visibility: F, externalTexture: {} }, buf(2)]),
        lum: bgl([samp(0), tex(1), buf(2)]),
        up: bgl([samp(0), tex(1), buf(2)]),
        final: bgl([samp(0), tex(1), tex(2), tex(3), buf(4)]),
      };

      if (this.ts) {
        this.qs = device.createQuerySet({ type: 'timestamp', count: 2 });
        this.qResolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.qRead = [0, 1, 2].map(() => device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      }

      this.supportsHdr = this.probeHdr();
      this.hdrOut = null;
      this.configure(false);
    }

    // Extended-range (EDR / Windows HDR) canvas support: Chrome 129+.
    probeHdr() {
      try {
        this.ctx.configure({
          device: this.device, format: 'rgba16float', colorSpace: 'display-p3',
          toneMapping: { mode: 'extended' }, alphaMode: 'opaque',
        });
        const cfg = this.ctx.getConfiguration?.();
        return !!(cfg && cfg.toneMapping && cfg.toneMapping.mode === 'extended');
      } catch {
        return false;
      }
    }

    configure(hdr) {
      if (this.hdrOut === hdr) return;
      this.hdrOut = hdr;
      this.format = hdr ? 'rgba16float' : this.preferred;
      this.ctx.configure(hdr
        ? { device: this.device, format: 'rgba16float', colorSpace: 'display-p3', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' }
        : { device: this.device, format: this.preferred, colorSpace: 'srgb', alphaMode: 'opaque' });
    }

    pipeline(kind, tier) {
      const hdr = kind === 'final' && this.hdrOut;
      const key = `${kind}|${tier}|${hdr ? 1 : 0}`;
      let p = this.pipes.get(key);
      if (p) return p;
      const code = VU.WGSL[kind]({ tier, hdrOut: hdr, f16: this.f16 && kind === 'up' });
      const module = this.device.createShaderModule({ code, label: key });
      module.getCompilationInfo?.().then((info) => {
        for (const m of info.messages) {
          if (m.type === 'error') console.error(`[VU] WGSL ${key} ${m.lineNum}:${m.linePos} ${m.message}`);
        }
      });
      p = this.device.createRenderPipeline({
        label: key,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.bgl[kind]] }),
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: kind === 'final' ? this.format : 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      });
      this.pipes.set(key, p);
      return p;
    }

    target(name, w, h) {
      const t = this.tex[name];
      if (t && t.width === w && t.height === h) return t;
      t?.destroy();
      const nt = this.device.createTexture({
        label: name, size: [w, h], format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.tex[name] = nt;
      this.views[name] = nt.createView();
      this.bgs = {};
      return nt;
    }

    bindGroup(key, kind, resources) {
      let bg = this.bgs[key];
      if (!bg) {
        bg = this.device.createBindGroup({
          layout: this.bgl[kind],
          entries: resources.map((resource, binding) => ({ binding, resource })),
        });
        this.bgs[key] = bg;
      }
      return bg;
    }

    pass(enc, pipe, bg, view, first, last) {
      const desc = {
        colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      };
      if (this.ts && this.timing && (first || last)) {
        desc.timestampWrites = { querySet: this.qs };
        if (first) desc.timestampWrites.beginningOfPassWriteIndex = 0;
        if (last) desc.timestampWrites.endOfPassWriteIndex = 1;
      }
      const p = enc.beginRenderPass(desc);
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.draw(3);
      p.end();
    }

    // o: { tier, tone, sharp, peak, strength, compare, outW, outH }
    render(video, o) {
      if (this.lost) throw new Error('WebGPU device lost');
      const sw = video.videoWidth, sh = video.videoHeight;
      if (!sw || !sh || video.readyState < 2) return;
      this.configure(o.tone === 2 && this.supportsHdr);

      const scaleUp = o.outW > sw || o.outH > sh;
      const useUp = o.tier > 0 && scaleUp;
      const useLum = o.tone > 0;
      const lw = Math.ceil(sw / 8), lh = Math.ceil(sh / 8);
      this.target('pre', sw, sh);
      this.target('lum', lw, lh);
      if (useUp) this.target('up', o.outW, o.outH);

      const u = this.u;
      u[0] = sw; u[1] = sh; u[2] = o.outW; u[3] = o.outH;
      u[4] = o.sharp; u[5] = o.tone; u[6] = o.peak; u[7] = o.strength;
      u[8] = o.compare ? 1 : 0; u[9] = (this.frame = (this.frame || 0) + 1) % 1024; u[10] = scaleUp ? 1 : 0; u[11] = 0;
      u[12] = lw; u[13] = lh; u[14] = 0; u[15] = 0;
      this.device.queue.writeBuffer(this.ubuf, 0, u);

      // Throws SecurityError for cross-origin (tainted) video; caller handles it.
      const ext = this.device.importExternalTexture({ source: video });
      const ub = { buffer: this.ubuf };
      const preBG = this.device.createBindGroup({
        layout: this.bgl.pre,
        entries: [{ binding: 0, resource: this.sampler }, { binding: 1, resource: ext }, { binding: 2, resource: ub }],
      });

      const readback = this.ts ? this.qRead.find((b) => b.mapState === 'unmapped') : null;
      this.timing = !!readback;

      const enc = this.device.createCommandEncoder();
      const V = this.views;
      const passes = [[this.pipeline('pre', o.tier), preBG, V.pre]];
      if (useLum) passes.push([this.pipeline('lum', o.tier), this.bindGroup('lum', 'lum', [this.sampler, V.pre, ub]), V.lum]);
      if (useUp) passes.push([this.pipeline('up', o.tier), this.bindGroup('up', 'up', [this.sampler, V.pre, ub]), V.up]);
      const mainView = useUp ? V.up : V.pre;
      passes.push([
        this.pipeline('final', o.tier),
        this.bindGroup(useUp ? 'finalUp' : 'finalPre', 'final', [this.sampler, mainView, V.pre, V.lum, ub]),
        this.ctx.getCurrentTexture().createView(),
      ]);
      passes.forEach(([pipe, bg, view], i) => this.pass(enc, pipe, bg, view, i === 0, i === passes.length - 1));

      if (readback) {
        enc.resolveQuerySet(this.qs, 0, 2, this.qResolve, 0);
        enc.copyBufferToBuffer(this.qResolve, 0, readback, 0, 16);
      }
      this.device.queue.submit([enc.finish()]);

      if (readback) {
        readback.mapAsync(GPUMapMode.READ).then(() => {
          const t = new BigUint64Array(readback.getMappedRange());
          const ms = Number(t[1] - t[0]) / 1e6;
          readback.unmap();
          if (ms > 0 && ms < 1000) this.gpuMs = this.gpuMs == null ? ms : this.gpuMs * 0.9 + ms * 0.1;
        }).catch(() => {});
      }
    }

    destroy() {
      this.destroyed = true;
      try { this.ctx.unconfigure(); } catch {}
      try { this.device.destroy(); } catch {}
    }
  }

  VU.WebGPUBackend = WebGPUBackend;
})();
