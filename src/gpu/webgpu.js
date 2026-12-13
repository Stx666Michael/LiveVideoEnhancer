// WebGPU backend: Metal on macOS / Apple Silicon, D3D12 on Windows.
// Zero-copy video import (importExternalTexture), trained upscaling networks
// (src/gpu/cnn.js), HDR analysis (src/shaders/hdr.js), GPU timing via
// 'timestamp-query', and true HDR output through an extended-range
// rgba16float canvas. Optional frame generation (src/gpu/framegen.js): the
// final pass then draws into a history texture and present() makes the
// displayed frames.
//
// Per frame, each block runs only if its switch needs it:
//   pre  ->  [HDR analysis: ana1..4, scene | neural HDR: thumbnail + grid
//   network, <= 30 Hz]  ->  [upscale: network (+ EASU to the final size) or
//   EASU]  ->  final (sharpen, deband, HDR/look).
(() => {
  const VU = (globalThis.__VU ||= {});

  // One GPU device per page, shared by every overlay and reused across video
  // changes. Chrome stops handing out new GPU contexts to a page that keeps
  // creating and discarding them, so we never create one per video.
  let shared = null;   // Promise of the current shared device record
  let current = null;  // The resolved record, for the lost handler

  async function createShared() {
    if (!navigator.gpu) throw new Error('WebGPU not available');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter (Chrome may be blocking GPU access for this page)');
    // float32-filterable: the neural HDR grid is sampled with hardware filtering.
    const requiredFeatures = ['shader-f16', 'timestamp-query', 'float32-filterable'].filter((f) => adapter.features.has(f));
    const device = await adapter.requestDevice({ requiredFeatures });
    const s = { device, lost: false, listeners: new Set(), pipes: new Map() };
    device.lost.then((info) => {
      s.lost = true;
      if (current === s) { shared = null; current = null; }
      if (info.reason !== 'destroyed') console.warn('[VU] WebGPU device lost:', info.message);
      s.listeners.forEach((fn) => fn(info));
    });
    device.addEventListener('uncapturederror', (e) => console.warn('[VU] WebGPU error:', e.error.message));

    s.sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear',
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    const F = GPUShaderStage.FRAGMENT;
    const samp = (binding) => ({ binding, visibility: F, sampler: {} });
    const tex = (binding) => ({ binding, visibility: F, texture: { sampleType: 'float' } });
    const buf = (binding) => ({ binding, visibility: F, buffer: {} });
    const bgl = (entries) => device.createBindGroupLayout({ entries });
    s.bgl = {
      pre: bgl([samp(0), { binding: 1, visibility: F, externalTexture: {} }, buf(2)]),
      up: bgl([samp(0), tex(1), buf(2)]),
      ana1: bgl([samp(0), tex(1), buf(2)]),
      down: bgl([samp(0), tex(1)]),
      scene: bgl([tex(0), tex(1), buf(2)]),
      final: bgl([samp(0), tex(1), tex(2), tex(3), tex(4), tex(5), tex(6), tex(7), buf(8)]),
      // Neural HDR: + the network's grid (src/gpu/itm.js).
      finalN: bgl([samp(0), tex(1), tex(2), tex(3), tex(4), tex(5), tex(6), tex(7), buf(8),
        { binding: 9, visibility: F, texture: { sampleType: 'float', viewDimension: '3d' } }]),
    };
    s.cnn = new VU.CnnRunner(device, s.sampler);
    current = s;
    return s;
  }

  async function getShared() {
    if (!shared) shared = createShared().catch((e) => { shared = null; throw e; });
    const s = await shared;
    if (s.lost) { shared = null; return getShared(); }
    return s;
  }

  // Throw away the shared device (after repeated errors) so the next
  // getShared() starts fresh. Every backend using it gets its lost callback.
  VU.resetGpuDevice = () => { current?.device.destroy(); shared = null; current = null; };

  // Final-pass shader tier per upscale method (sharpening flavour).
  const FINAL_TIER = { off: 1, perf: 0, easu: 1, easuQ: 2, easuA: 3 };
  const PRE_TIER = { easuQ: 2, easuA: 3 };
  const UP_TIER = { easu: 1, easuQ: 2, easuA: 3 };

  let texIds = 0;

  class WebGPUBackend {
    static async create(canvas) {
      const s = await getShared();
      const ctx = canvas.getContext('webgpu');
      if (!ctx) throw new Error('Could not get a webgpu canvas context');
      return new WebGPUBackend(canvas, s, ctx);
    }

    constructor(canvas, s, ctx) {
      const device = s.device;
      this.name = 'WebGPU';
      this.canvas = canvas;
      this.shared = s;
      this.device = device;
      this.ctx = ctx;
      this.cnn = s.cnn;
      this.f16 = device.features.has('shader-f16');
      this.ts = device.features.has('timestamp-query');
      this.preferred = navigator.gpu.getPreferredCanvasFormat();
      this.lost = false;
      this.gpuMs = null;
      this.onLost = null;
      this.pipes = s.pipes;   // compiled pipelines are shared too: restarts are instant
      this.sampler = s.sampler;
      this.bgl = s.bgl;
      this.tex = {};
      this.bgs = new Map();
      this.u = new Float32Array(24);
      this.u2 = new Float32Array(24);
      this.tu = new Float32Array(4);
      this.pp = 0;
      this.lastT = 0;
      this.used = { method: null, net: null };
      this.itm = VU.ItmRunner ? new VU.ItmRunner(device) : null; // neural HDR
      this.hdrEngine = null;  // what the last HDR frame used: 'classic' | 'neural'

      this.lostListener = () => {
        if (this.destroyed) return;
        this.lost = true;
        this.onLost?.();
      };
      s.listeners.add(this.lostListener);

      const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
      this.ubuf = device.createBuffer({ size: 96, usage: U });
      this.ub2 = device.createBuffer({ size: 96, usage: U });
      this.tbuf = device.createBuffer({ size: 16, usage: U });
      this.dummy = this.makeTex('dummy', 1, 1);

      if (this.ts) {
        // 0 start, 1 end of final, 2 end of frame-generation source work,
        // 3/4 neural HDR network pass.
        this.qs = device.createQuerySet({ type: 'timestamp', count: 5 });
        this.qResolve = device.createBuffer({ size: 40, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.qRead = [0, 1, 2].map(() => device.createBuffer({ size: 40, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      }
      this.fg = VU.FrameGen ? new VU.FrameGen(this) : null;
      this.fgLive = false;     // the last frame went to frame-generation history
      this.flowMs = null;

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

    // fmt: target format of the final pass (the canvas's, or frame-generation
    // history's).
    // neural: the final pass's neural HDR variant (binds the grid too).
    pipeline(kind, tier, fmt = this.format, neural = false) {
      const hdr = kind === 'final' && this.hdrOut;
      const key = `${kind}|${tier}|${hdr ? 1 : 0}|${kind === 'final' ? fmt : ''}${neural ? '|N' : ''}`;
      let p = this.pipes.get(key);
      if (p) return p;
      const gen = VU.WGSL[kind] || VU.HDR[kind];
      const code = gen({ tier, hdrOut: hdr, f16: this.f16 && kind === 'up', neural });
      const module = this.device.createShaderModule({ code, label: key });
      module.getCompilationInfo?.().then((info) => {
        for (const m of info.messages) {
          if (m.type === 'error') console.error(`[VU] WGSL ${key} ${m.lineNum}:${m.linePos} ${m.message}`);
        }
      });
      p = this.device.createRenderPipeline({
        label: key,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.bgl[neural ? 'finalN' : kind]] }),
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: kind === 'final' ? fmt : 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      });
      this.pipes.set(key, p);
      return p;
    }

    makeTex(label, w, h) {
      const t = this.device.createTexture({
        label, size: [w, h], format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      t.vuId = ++texIds;
      t.vuView = t.createView();
      return t;
    }

    // A named texture of the given size; returns [texture, isNew].
    target(name, w, h) {
      const t = this.tex[name];
      if (t && t.width === w && t.height === h) return [t, false];
      t?.destroy();
      const nt = this.makeTex(name, w, h);
      this.tex[name] = nt;
      this.bgs.clear();
      return [nt, true];
    }

    bindGroup(kind, resources) {
      for (const r of resources) {
        // Textures made elsewhere (the network runner) get an id + view too.
        if (r instanceof GPUTexture && !r.vuId) { r.vuId = ++texIds; r.vuView = r.createView(); }
      }
      const key = kind + ':' + resources.map((r) => (r.vuId ? 't' + r.vuId : r === this.sampler ? 's' : r.buffer?.label || 'b')).join(',');
      let bg = this.bgs.get(key);
      if (!bg) {
        if (this.bgs.size > 64) this.bgs.clear();
        bg = this.device.createBindGroup({
          layout: this.bgl[kind],
          entries: resources.map((r, binding) => ({ binding, resource: r.vuView || r })),
        });
        this.bgs.set(key, bg);
      }
      return bg;
    }

    pass(enc, pipe, bg, view, ts) {
      const desc = {
        colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      };
      if (ts) desc.timestampWrites = { querySet: this.qs, ...ts };
      const p = enc.beginRenderPass(desc);
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.draw(3);
      p.end();
    }

    packParams(u, o, sw, sh, mainW, mainH, lum) {
      u[0] = sw; u[1] = sh; u[2] = o.outW; u[3] = o.outH;
      u[4] = o.sharp; u[5] = o.tone; u[6] = o.peak; u[7] = o.strength;
      u[8] = o.compare ? 1 : 0; u[9] = (this.frame = ((this.frame || 0) + 1) % 4096); u[10] = o.tone > 0 ? 1 : 0;
      u[11] = Math.max(1.01, o.headroom || o.peak);
      u[12] = lum[0]; u[13] = lum[1]; u[14] = mainW; u[15] = mainH;
      u[16] = o.reach; u[17] = o.shaping; u[18] = o.boost; u[19] = o.wide;
      u[20] = o.lights; u[21] = o.debug?.plainMaps ? 1 : 0; u[22] = o.debug?.view ? 1 : 0;
      u[23] = o.neuralStrength ?? 1;
    }

    // source: <video> or VideoFrame.
    // o: { up: 'off'|'perf'|'easu'|'easuQ'|'easuA'|'cnn', net, netFallback, sharp,
    //      tone: 0 none | 1 HDR look | 2 HDR, peak, headroom, reach, shaping, boost,
    //      wide, lights, strength, compare, outW, outH,
    //      engine: 'classic' | 'neural' (true HDR only), neuralStrength,
    //      fg: { tier, m (media time), maxGap } for frame generation }
    render(source, o) {
      if (this.lost) throw new Error('WebGPU device lost');
      const sw = source.videoWidth ?? source.displayWidth;
      const sh = source.videoHeight ?? source.displayHeight;
      if (!sw || !sh || (source.readyState !== undefined && source.readyState < 2)) return;
      this.configure(o.tone === 2 && this.supportsHdr);
      const dev = this.device;
      const now = performance.now();
      const dt = this.lastT ? Math.min(0.25, Math.max(0, (now - this.lastT) / 1000)) : 0;
      this.lastT = now;

      // Which upscaler actually runs.
      const scale = Math.max(o.outW / sw, o.outH / sh);
      let method = o.up;
      if (method === 'cnn' && scale < 1.3) method = o.netFallback;
      if (method === 'cnn' && !this.cnn.ready(o.net)) method = o.netFallback;
      if (method !== 'off' && method !== 'perf' && scale <= 1.01) method = method === 'cnn' ? 'easu' : method;
      const net = method === 'cnn' ? o.net : null;
      // upscaled: false when the output is no bigger than the video, so
      // nothing upscales (the final pass just reads the video).
      const upscaled = method === 'cnn' || ((!!UP_TIER[method] || method === 'perf') && scale > 1.01);
      this.used = { method, net, scale, upscaled };

      const [pre] = this.target('pre', sw, sh);
      // Neural HDR: true HDR output only; the classic engine runs until the
      // network has loaded (or if it can't).
      const neural = o.tone === 2 && o.engine === 'neural' && !!this.itm && this.itm.ready();
      this.hdrEngine = o.tone === 2 ? (neural ? 'neural' : 'classic') : null;
      const useAna = o.tone > 0 && !neural;
      let reset = false;
      let sizes = null;
      if (useAna) {
        sizes = VU.anaSizes(sw, sh);
        const names = ['ana1', 'ana2', 'ana3', 'ana4'];
        names.forEach((n, i) => { if (this.target(n, ...sizes[i])[1]) reset = true; });
        for (const k of [0, 1]) if (this.target(`scene${k}`, 1, 1)[1]) reset = true;
        if (this.toneWas !== true) reset = true;
      }
      this.toneWas = useAna;

      const ub = { buffer: this.ubuf };
      const ub2 = { buffer: this.ub2 };
      const tb = { buffer: this.tbuf };
      this.ubuf.label = 'u'; this.ub2.label = 'u2'; this.tbuf.label = 'tb';

      // Throws SecurityError for cross-origin (tainted) video; caller handles it.
      const ext = dev.importExternalTexture({ source });
      const preBG = dev.createBindGroup({
        layout: this.bgl.pre,
        entries: [{ binding: 0, resource: this.sampler }, { binding: 1, resource: ext }, { binding: 2, resource: ub }],
      });

      const readback = this.ts ? this.qRead.find((b) => b.mapState === 'unmapped') : null;
      const enc = dev.createCommandEncoder();
      const preTier = method === 'cnn' ? (net.startsWith('fsrcnnx') ? 2 : 0) : (PRE_TIER[method] || 0);
      this.pass(enc, this.pipeline('pre', preTier), preBG, pre.vuView, readback ? { beginningOfPassWriteIndex: 0 } : null);

      // Neural HDR: thumbnail of the video -> network -> smoothed grid.
      let itmRan = false;
      if (neural) {
        if (o.debug?.resetScene) this.itm.reset();
        // debug.itmHold (tests): keep the current grid, time the rest alone.
        if (!(o.debug?.itmHold && this.itm.have)) itmRan = this.itm.encode(enc, ext, now, {
          ts: readback ? { querySet: this.qs, beginningOfPassWriteIndex: 3, endOfPassWriteIndex: 4 } : null,
        });
      } else if (this.itm && o.tone !== 2) {
        this.itm.reset();
      }

      // HDR analysis.
      const cur = this.pp, prev = 1 - this.pp;
      if (useAna) {
        this.tu[0] = dt; this.tu[1] = reset || o.debug?.resetScene ? 1 : 0; this.tu[2] = sizes[0][0]; this.tu[3] = sizes[0][1];
        dev.queue.writeBuffer(this.tbuf, 0, this.tu);
        const T = this.tex;
        this.pass(enc, this.pipeline('ana1', 0), this.bindGroup('ana1', [this.sampler, pre, tb]), T.ana1.vuView);
        this.pass(enc, this.pipeline('down', 0), this.bindGroup('down', [this.sampler, T.ana1]), T.ana2.vuView);
        this.pass(enc, this.pipeline('down', 0), this.bindGroup('down', [this.sampler, T.ana2]), T.ana3.vuView);
        this.pass(enc, this.pipeline('down', 0), this.bindGroup('down', [this.sampler, T.ana3]), T.ana4.vuView);
        this.pass(enc, this.pipeline('scene', 0), this.bindGroup('scene', [T.ana3, T[`scene${prev}`], tb]), T[`scene${cur}`].vuView);
        this.pp = prev;
      }

      // Upscale.
      let main = pre, mainW = sw, mainH = sh;
      if (method === 'cnn') {
        let big = this.cnn.encode(enc, net, pre, sw, sh);
        let bw = sw * 2, bh = sh * 2;
        if (scale >= 3.5) { big = this.cnn.encode(enc, net, big, bw, bh); bw *= 2; bh *= 2; }
        if (o.outW > bw * 1.01 || o.outH > bh * 1.01) {
          // Network output -> final size with full-colour EASU.
          const [up] = this.target('up', o.outW, o.outH);
          this.packParams(this.u2, o, bw, bh, bw, bh, [1, 1]);
          dev.queue.writeBuffer(this.ub2, 0, this.u2);
          const stage2 = o.stage2 ?? (VU.NETS[net]?.stage2 || 'easu');
          this.pass(enc, this.pipeline('up', stage2 === 'catmull' ? 4 : 2), this.bindGroup('up', [this.sampler, big, ub2]), up.vuView);
          main = up; mainW = o.outW; mainH = o.outH;
        } else {
          main = big; mainW = bw; mainH = bh;
        }
      } else if (UP_TIER[method] && scale > 1.01) {
        const [up] = this.target('up', o.outW, o.outH);
        this.pass(enc, this.pipeline('up', UP_TIER[method]), this.bindGroup('up', [this.sampler, pre, ub]), up.vuView);
        main = up; mainW = o.outW; mainH = o.outH;
      }

      // Frame generation: draw into history instead of the canvas, once its
      // pipelines are compiled (until then, straight to the canvas as usual).
      const fgOn = !!(o.fg && this.fg && !o.debugTarget && this.fg.ensure(o.fg.tier, this.format));
      if (!fgOn && this.fg?.active && (!o.fg || this.fg.tier !== o.fg.tier)) this.fg.release();
      this.fgLive = fgOn;
      let finalFmt = this.format, histTex = null;
      if (fgOn) {
        finalFmt = this.hdrOut ? 'rgba16float' : 'rgba8unorm';
        this.fg.configure(o.fg.tier, sw, sh, o.outW, o.outH, finalFmt);
        histTex = this.fg.beginFrame(o.fg.m);
      }

      const lum = useAna ? sizes[1] : [1, 1];
      this.packParams(this.u, { ...o, sharp: method === 'off' ? 0 : o.sharp }, sw, sh, mainW, mainH, lum);
      if (o.debug?.noDeband) this.u[10] = 0;
      dev.queue.writeBuffer(this.ubuf, 0, this.u);

      const T = this.tex, D = this.dummy;
      const finalTier = method === 'cnn' ? (net.startsWith('fsrcnnx') ? 2 : 3) : FINAL_TIER[method];
      const fbg = this.bindGroup(neural ? 'finalN' : 'final', [
        this.sampler, main, pre,
        useAna ? T.ana1 : D, useAna ? T.ana2 : D,
        useAna ? T.ana3 : D, useAna ? T.ana4 : D, useAna ? T[`scene${cur}`] : D, ub,
        ...(neural ? [this.itm.grid] : []),
      ]);
      // o.debugTarget (tests): render into a texture instead of the canvas.
      const finalView = o.debugTarget ? o.debugTarget.createView()
        : histTex ? histTex.vuView : this.ctx.getCurrentTexture().createView();
      this.pass(enc, this.pipeline('final', finalTier, finalFmt, neural), fbg, finalView,
        readback ? { endOfPassWriteIndex: 1 } : null);
      if (fgOn) {
        this.fg.engine = o.fg.engine || 'search';
        this.fg.encodeSource(enc, pre, sw, sh, o.fg.maxGap ?? 0.2,
          readback ? { querySet: this.qs, endOfPassWriteIndex: 2 } : null);
      }

      const nq = itmRan ? 5 : fgOn ? 3 : 2;
      if (readback) {
        enc.resolveQuerySet(this.qs, 0, nq, this.qResolve, 0);
        enc.copyBufferToBuffer(this.qResolve, 0, readback, 0, nq * 8);
      }
      dev.queue.submit([enc.finish()]);
      if (fgOn) this.fg.afterSubmit();

      if (readback) {
        readback.mapAsync(GPUMapMode.READ).then(() => {
          const t = new BigUint64Array(readback.getMappedRange());
          const ms = Number(t[1] - t[0]) / 1e6;
          const fms = fgOn ? Number(t[2] - t[1]) / 1e6 : null;
          if (itmRan) this.itm.noteMs(Number(t[4] - t[3]) / 1e6);
          readback.unmap();
          if (ms > 0 && ms < 1000) this.gpuMs = this.gpuMs == null ? ms : this.gpuMs * 0.9 + ms * 0.1;
          if (fms != null && fms >= 0 && fms < 1000) this.flowMs = this.flowMs == null ? fms : this.flowMs * 0.9 + fms * 0.1;
        }).catch(() => {});
      }
    }

    // Frame generation: shows the frame between history frames seqA and seqB
    // at phase t (0..1). opts: { compare, view (tests) }.
    present(seqA, seqB, t, opts = {}) {
      if (this.lost) throw new Error('WebGPU device lost');
      if (!this.fgLive) return false;
      const view = opts.view || this.ctx.getCurrentTexture().createView();
      return this.fg.present(view, opts.format || this.format, seqA, seqB, t, opts);
    }

    // Stop frame generation and free its memory.
    stopFrameGen() {
      this.fgLive = false;
      if (this.fg?.active) this.fg.release();
      this.flowMs = null;
    }

    // Frees this overlay's resources only; the shared device stays alive.
    destroy() {
      this.destroyed = true;
      this.fg?.destroy();
      this.itm?.destroy();
      this.shared.listeners.delete(this.lostListener);
      try { this.ctx.unconfigure(); } catch {}
      for (const t of Object.values(this.tex)) t.destroy();
      this.dummy.destroy();
      this.ubuf.destroy();
      this.ub2.destroy();
      this.tbuf.destroy();
      if (this.ts) { this.qs.destroy(); this.qResolve.destroy(); this.qRead.forEach((b) => b.destroy()); }
      this.tex = {};
      this.bgs.clear();
    }
  }

  VU.WebGPUBackend = WebGPUBackend;
})();
