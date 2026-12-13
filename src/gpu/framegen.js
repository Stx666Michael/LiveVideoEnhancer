// Frame generation on WebGPU: keeps the last three rendered frames (after
// upscaling / HDR, at output size), estimates motion between consecutive
// frames at low resolution, and makes in-between frames on demand.
// Shaders: src/shaders/flow.js. Timing (which pair, which t) comes from
// src/pacing.js through the enhancer.
//
//   encodeSource()  once per source frame, in the backend's command encoder:
//                   [FlowNet], luma pyramid, motion A->B (+ B->A), consistency, summary
//   present()       once per display refresh that shows something new:
//                   [motion at t] -> warp into the canvas
//
// Pipelines are compiled asynchronously the first time a tier/format is
// needed; until they're ready the backend keeps drawing straight to the
// canvas, so a slow shader compile never stalls playback.
//
// Motion engine (this.engine, from the fgEngine setting):
//   'search'  block matching only (src/shaders/flow.js)
//   'neural'  plus LiveGameEnhancer's FlowNet (src/gpu/flownet.js) on 512x288
//             copies of the source frames: its vectors are extra candidates on
//             every search level and its occlusion joins the consistency
//             check. The search still decides each block's vector, at full
//             working resolution. Until the network has loaded (or if it
//             can't), the search runs alone.
(() => {
  const VU = (globalThis.__VU ||= {});
  const T = () => VU.FG_TIERS;
  const RG = 'rg16float';
  const RGBA = 'rgba16float';
  const SLOT = 256;        // uniform slot stride (minUniformBufferOffsetAlignment)
  const SLOTS = 24;

  // Tuning (see test/framegen.html).
  const K = {
    lambda: [0.03, 0.0075, 0.015], // per tier: relative cost per pixel of distance from the parent vector
    lambdaCoarse: 0.1,     // coarsest level: per pixel of motion (repeating patterns alias there)
    zeroBias: 0.05,        // prefer "no motion" on near-ties (static content)
    edge: 0,               // penalty per pixel a vector points outside the frame (0: content leaving the frame keeps its motion)
    floor: 0.002,          // texture energy floor (flat blocks)
    radius: 6,             // full search on the coarsest level
    occ: [3, 8, 0.9],      // forward/backward inconsistency (working px) -> occlusion; strength
    stat: [0.95, 1.25, 1.15, 0.12], // pair match ratio: conf lo/hi, cut; cut brightness jump
  };
  VU.FG_TUNING = K;

  let texIds = 0;

  function layouts(device) {
    const F = GPUShaderStage.FRAGMENT;
    const samp = (binding) => ({ binding, visibility: F, sampler: {} });
    const tex = (binding) => ({ binding, visibility: F, texture: { sampleType: 'float' } });
    const buf = (binding) => ({ binding, visibility: F, buffer: {} });
    const bgl = (entries) => device.createBindGroupLayout({ entries });
    return {
      lum0: bgl([samp(0), tex(1), buf(2)]),
      lumDown: bgl([samp(0), tex(1), buf(2)]),
      me: bgl([samp(0), tex(1), tex(2), tex(3), tex(4), buf(5), tex(6)]),
      fb: bgl([samp(0), tex(1), tex(2), buf(3), tex(4)]),
      stat: bgl([tex(0), tex(1), tex(2), buf(3)]),
      tflow: bgl([samp(0), tex(1), tex(2), tex(3), tex(4), buf(5)]),
      warp: bgl([samp(0), tex(1), tex(2), tex(3), tex(4), tex(5), tex(6), buf(7)]),
    };
  }

  class FrameGen {
    constructor(backend) {
      const s = backend.shared;
      this.dev = backend.device;
      this.shared = s;
      this.sampler = backend.sampler;
      this.f16 = backend.f16;
      s.fgBgl ||= layouts(this.dev);
      s.fgPending ||= new Map();
      this.bgl = s.fgBgl;
      this.pipes = s.pipes;
      this.ts = backend.ts;
      this.cfgKey = null;
      this.tex = [];
      this.bgs = new Map();
      this.frames = [];          // { seq, slot, m } oldest first, at most 3
      this.pairs = new Map();    // seq of B -> { ring, seqA }
      this.seq = 0;
      this.ring = 0;
      this.presentMs = null;
      this.failed = false;
      this.engine = 'search';
      this.net = null;            // FlowNetRunner, made when the neural engine is first used
      this.netSeq = [0, 0, 0];    // per history slot: seq of the frame whose network features it holds
      this.netUsed = false;       // the last pair's search had the network's vectors
      this.uf = new Float32Array((SLOTS * SLOT) / 4);
      const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
      this.ub = this.dev.createBuffer({ size: SLOTS * SLOT, usage: U, label: 'fg-src' });
      this.pf = new Float32Array((2 * SLOT) / 4);
      this.pb = this.dev.createBuffer({ size: 2 * SLOT, usage: U, label: 'fg-present' });
      this.dummy = this.make('fg-dummy', 1, 1, RGBA);
      if (this.ts) {
        this.qs = this.dev.createQuerySet({ type: 'timestamp', count: 2 });
        this.qResolve = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.qRead = [0, 1, 2].map(() => this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      }
    }

    // ---------- pipelines ----------
    pipe(kind, tier, fmt) {
      const tierDep = kind === 'me' || kind === 'tflow' || kind === 'warp';
      const f16 = kind === 'me' && this.f16;
      const key = `fg|${kind}|${tierDep ? tier : 0}|${fmt}|${f16 ? 1 : 0}`;
      const p = this.pipes.get(key);
      if (p) return p;
      const pend = this.shared.fgPending;
      if (pend.get(key) === 'failed') { this.failed = true; return null; }
      if (!pend.has(key)) {
        const dev = this.dev;
        const code = VU.FLOW[kind]({ tier: tierDep ? tier : 0, f16 });
        const module = dev.createShaderModule({ code, label: key });
        module.getCompilationInfo?.().then((info) => {
          for (const m of info.messages) {
            if (m.type === 'error') console.error(`[VU] WGSL ${key} ${m.lineNum}:${m.linePos} ${m.message}`);
          }
        });
        const pr = dev.createRenderPipelineAsync({
          label: key,
          layout: dev.createPipelineLayout({ bindGroupLayouts: [this.bgl[kind]] }),
          vertex: { module, entryPoint: 'vs' },
          fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }] },
          primitive: { topology: 'triangle-list' },
        }).then((pl) => { this.pipes.set(key, pl); pend.delete(key); })
          .catch((e) => { console.error(`[VU] frame generation pipeline ${key}:`, e.message || e); pend.set(key, 'failed'); });
        pend.set(key, pr);
      }
      return null;
    }

    // True when every pipeline this tier needs (for this canvas format) is
    // compiled. Starts the compiles otherwise.
    ensure(tier, canvasFmt) {
      const ti = T()[tier];
      const need = [['lum0', RG], ['lumDown', RG], ['me', RGBA], ['stat', RGBA], ['warp', canvasFmt]];
      if (ti.both) need.push(['fb', RGBA]);
      if (ti.tflow) need.push(['tflow', RGBA]);
      let ok = true;
      for (const [k, f] of need) if (!this.pipe(k, tier, f)) ok = false;
      return ok;
    }

    // ---------- resources ----------
    make(label, w, h, format) {
      const t = this.dev.createTexture({
        label, size: [w, h], format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | (VU.fgDebug ? GPUTextureUsage.COPY_SRC : 0),
      });
      t.vuId = `f${++texIds}`;
      t.vuView = t.createView();
      this.tex.push(t);
      return t;
    }

    release() {
      for (const t of this.tex) if (t !== this.dummy) t.destroy();
      this.tex = this.dummy ? [this.dummy] : [];
      this.bgs.clear();
      this.cfgKey = null;
      this.hist = null;
      this.reset();
    }

    reset() {
      this.frames = [];
      this.pairs.clear();
      this.pending = null;
    }

    get active() { return !!this.hist; }

    // (Re)allocates for this tier / source size / output size / history format.
    configure(tier, sw, sh, outW, outH, histFmt) {
      const key = `${tier}|${sw}x${sh}|${outW}x${outH}|${histFmt}`;
      if (key === this.cfgKey) return;
      this.release();
      this.cfgKey = key;
      this.tier = tier;
      const ti = T()[tier];
      const sc = Math.min(1, Math.sqrt(ti.pixels / (sw * sh)));
      let w = Math.max(32, Math.round(sw * sc)), h = Math.max(32, Math.round(sh * sc));
      this.lv = [[w, h]];
      while (Math.min(w, h) >= 48 && this.lv.length < 6) {
        w = Math.ceil(w / 2); h = Math.ceil(h / 2);
        this.lv.push([w, h]);
      }
      this.fl = this.lv.map(([a, b]) => [Math.ceil(a / 4), Math.ceil(b / 4)]);
      const L = this.lv.length;
      this.histFmt = histFmt;
      this.hist = [0, 1, 2].map((i) => this.make(`fg-hist${i}`, outW, outH, histFmt));
      this.pyr = [0, 1, 2].map((i) => this.lv.map(([a, b], k) => this.make(`fg-pyr${i}.${k}`, a, b, RG)));
      this.mf = this.fl.map(([a, b], k) => this.make(`fg-mf${k}`, a, b, RGBA));
      this.mb = ti.both ? this.fl.map(([a, b], k) => this.make(`fg-mb${k}`, a, b, RGBA)) : null;
      const [fw, fh] = this.fl[0];
      this.pF = [0, 1].map((i) => this.make(`fg-pF${i}`, fw, fh, RGBA));
      this.pB = ti.both ? [0, 1].map((i) => this.make(`fg-pB${i}`, fw, fh, RGBA)) : null;
      this.pS = [0, 1].map((i) => this.make(`fg-pS${i}`, 1, 1, RGBA));
      this.tf = ti.tflow ? this.make('fg-tf', fw, fh, RGBA) : null;
      this.levels = L;
    }

    bind(kind, res, label) {
      const key = kind + ':' + res.map((r) => r.vuId || (r === this.sampler ? 's' : `${r.buffer.label}@${r.offset}`)).join(',');
      let bg = this.bgs.get(key);
      if (!bg) {
        if (this.bgs.size > 256) this.bgs.clear();
        bg = this.dev.createBindGroup({
          label, layout: this.bgl[kind],
          entries: res.map((r, binding) => ({ binding, resource: r.vuView || r })),
        });
        this.bgs.set(key, bg);
      }
      return bg;
    }

    pass(enc, pipe, bg, view, ts) {
      const desc = { colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] };
      if (ts) desc.timestampWrites = ts;
      const p = enc.beginRenderPass(desc);
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.draw(3);
      p.end();
    }

    // ---------- per source frame ----------
    // Picks the history slot for a frame with media time m. The same m again
    // (a re-render after a settings change) reuses its slot.
    beginFrame(m) {
      const last = this.frames[this.frames.length - 1];
      if (last && Math.abs(last.m - m) < 1e-6) {
        this.pending = { ...last, replace: true };
        return this.hist[last.slot];
      }
      if (last && m < last.m) this.reset(); // went backwards: seek or loop
      const used = new Set(this.frames.slice(-2).map((f) => f.slot));
      const slot = [0, 1, 2].find((i) => !used.has(i));
      this.pending = { seq: ++this.seq, slot, m, replace: false };
      return this.hist[slot];
    }

    // Uniform slot helper: 20 floats at slot i.
    u(i, a, b = [0, 0, 0, 0], c = [0, 0, 0, 0], d = [0, 0, 0, 0], e = [0, 0, 0, 0]) {
      const o = (i * SLOT) / 4;
      this.uf.set(a, o); this.uf.set(b, o + 4); this.uf.set(c, o + 8); this.uf.set(d, o + 12); this.uf.set(e, o + 16);
      return { buffer: this.ub, offset: i * SLOT, size: 80 };
    }

    // The neural engine's runner, once its weights and pipelines are ready
    // (starts loading them on first call). null for the search engine.
    netRunner() {
      if (this.engine !== 'neural') return null;
      this.net ||= new VU.FlowNetRunner(this.dev, { timestamps: !!this.ts });
      return this.net.ready() ? this.net : null;
    }

    // 'loading' | 'ready' | 'failed' | null (search engine).
    get netState() {
      if (this.engine !== 'neural') return null;
      if (!this.net) return 'loading';
      return this.net.failed() ? 'failed' : this.net.ready() ? 'ready' : 'loading';
    }

    get netMs() { return this.net?.ms ?? null; }

    // After the backend submits the encoder encodeSource wrote to.
    afterSubmit() { this.net?.collect(); }

    // Records the luma pyramid of the pending frame and the motion between it
    // and the previous frame (when they're close enough in time).
    // ts: { querySet, endOfPassWriteIndex } for the last pass, or null.
    encodeSource(enc, pre, sw, sh, maxGap, ts) {
      const f = this.pending;
      this.pending = null;
      if (!f) return;
      const tier = this.tier;
      const ti = T()[tier];
      const P = (k, f2) => this.pipe(k, tier, f2);
      let us = 0;
      const passes = [];
      const pyr = this.pyr[f.slot];
      const [w0, h0] = this.lv[0];
      passes.push([P('lum0', RG), this.bind('lum0', [this.sampler, pre, this.u(us++, [sw, sh, w0, h0])]), pyr[0].vuView]);
      for (let k = 1; k < this.levels; k++) {
        const [a, b] = this.lv[k - 1], [c, d] = this.lv[k];
        passes.push([P('lumDown', RG), this.bind('lumDown', [this.sampler, pyr[k - 1], this.u(us++, [a, b, c, d])]), pyr[k].vuView]);
      }

      // Commit the frame record.
      if (f.replace) {
        // Same slot, same seq: pairs ending here are recomputed below.
      } else {
        this.frames.push({ seq: f.seq, slot: f.slot, m: f.m });
        while (this.frames.length > 3) this.frames.shift();
      }
      const idx = this.frames.findIndex((x) => x.seq === f.seq);
      const A = idx > 0 ? this.frames[idx - 1] : null;
      const B = this.frames[idx];
      for (const k of [...this.pairs.keys()]) if (!this.frames.some((x) => x.seq === k)) this.pairs.delete(k);

      // Neural engine: this frame's network features, and the pair's motion
      // (when the previous frame's features are there).
      const net = this.netRunner();
      let netPair = false;
      if (net) {
        const pairOk = A && B.m > A.m && B.m - A.m <= maxGap && this.netSeq[A.slot] === A.seq;
        netPair = net.encode(enc, pre, B.slot, pairOk ? A.slot : null);
        this.netSeq[B.slot] = B.seq;
      }
      this.netUsed = netPair;
      const NS = VU.FLOWNET?.SPEC;

      if (A && B.m > A.m && B.m - A.m <= maxGap) {
        const old = this.pairs.get(B.seq);
        const ring = old ? old.ring : (this.ring ^= 1);
        for (const [k, p] of this.pairs) if (p.ring === ring && k !== B.seq) this.pairs.delete(k);
        const prevPair = this.pairs.get(A.seq);
        const L = this.levels;
        const dirs = ti.both ? [['F', A, B], ['B', B, A]] : [['F', A, B]];
        for (const [dir, X, Y] of dirs) {
          const scratch = dir === 'F' ? this.mf : this.mb;
          const temporal = prevPair ? (dir === 'F' ? this.pF : this.pB)[prevPair.ring] : null;
          for (let k = L - 1; k >= 0; k--) {
            const [lw, lh] = this.lv[k];
            const [fw, fh] = this.fl[k];
            const par = k < L - 1 ? scratch[k + 1] : this.dummy;
            const [pw, ph] = k < L - 1 ? this.fl[k + 1] : [1, 1];
            const target = k === 0 && !ti.both ? this.pF[ring] : scratch[k];
            const uni = this.u(us++,
              [lw, lh, fw, fh],
              [pw, ph, k < L - 1 ? 1 : 0, temporal ? 1 : 0],
              [K.radius, k === L - 1 ? K.lambdaCoarse : K.lambda[tier], k === 0 && ti.sub ? 1 : 0, 1 / (1 << k)],
              [ti.refine, K.zeroBias, K.edge, K.floor],
              netPair ? [lw / NS.IW, lh / NS.IH, 1, dir === 'F' ? 0 : 1] : [0, 0, 0, 0]);
            passes.push([P('me', RGBA),
              this.bind('me', [this.sampler, this.pyr[X.slot][k], this.pyr[Y.slot][k], par, temporal || this.dummy, uni,
                netPair ? net.flow : this.dummy]),
              target.vuView]);
          }
        }
        if (ti.both) {
          const occ = netPair ? net.occ : this.dummy;
          const uF = this.u(us++, [w0, h0, ...this.fl[0]], [netPair ? 1 : 0, 0, K.occ[1], 0]);
          const uB = this.u(us++, [w0, h0, ...this.fl[0]], [netPair ? 1 : 0, 1, K.occ[1], 0]);
          passes.push([P('fb', RGBA), this.bind('fb', [this.sampler, this.mf[0], this.mb[0], uF, occ]), this.pF[ring].vuView]);
          passes.push([P('fb', RGBA), this.bind('fb', [this.sampler, this.mb[0], this.mf[0], uB, occ]), this.pB[ring].vuView]);
        }
        const Lc = L - 1;
        const coarseF = Lc === 0 && !ti.both ? this.pF[ring] : this.mf[Lc];
        passes.push([P('stat', RGBA),
          this.bind('stat', [this.pyr[A.slot][Lc], this.pyr[B.slot][Lc], coarseF, this.u(us++, [0, 0, 0, 0], K.stat)]),
          this.pS[ring].vuView]);
        this.pairs.set(B.seq, { ring, seqA: A.seq });
      }

      this.dev.queue.writeBuffer(this.ub, 0, this.uf, 0, (us * SLOT) / 4);
      passes.forEach(([pipe, bg, view], i) => this.pass(enc, pipe, bg, view, i === passes.length - 1 ? ts : null));
    }

    // ---------- per displayed frame ----------
    // Draws the frame between seqA and seqB at phase t into view. Shows a real
    // frame when t is 0 or 1, or when no motion is known for that pair.
    present(view, fmt, seqA, seqB, t, opts = {}) {
      if (!this.hist) return false;
      const A = this.frames.find((f) => f.seq === seqA);
      const B = this.frames.find((f) => f.seq === seqB);
      if (!A && !B) return false;
      const tier = this.tier;
      const ti = T()[tier];
      const pair = B && A && seqA !== seqB ? this.pairs.get(seqB) : null;
      let mode = 0;
      if (!pair || pair.seqA !== seqA) mode = !B || (A && t < 0.5) ? 1 : 2;
      else if (t <= 0) mode = 1;
      else if (t >= 1) mode = 2;
      const fA = A || B, fB = B || A;

      const warpPipe = this.pipe('warp', tier, fmt);
      if (!warpPipe) return false;
      const dev = this.dev;
      const enc = dev.createCommandEncoder();
      const readback = this.ts ? this.qRead.find((b) => b.mapState === 'unmapped') : null;
      const [w0, h0] = this.lv[0];
      const [fw, fh] = this.fl[0];
      const o = SLOT / 4;
      let flow = this.dummy, stat = this.dummy;
      const interp = mode === 0;
      let first = true;
      if (interp) {
        stat = this.pS[pair.ring];
        flow = this.pF[pair.ring];
        if (ti.tflow) {
          this.pf.set([w0, h0, fw, fh, t, K.occ[0], K.occ[1], K.occ[2], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0);
          const bg = this.bind('tflow', [this.sampler, this.pyr[fA.slot][0], this.pyr[fB.slot][0],
            this.pF[pair.ring], this.pB[pair.ring], { buffer: this.pb, offset: 0, size: 80 }]);
          this.pass(enc, this.pipe('tflow', tier, RGBA), bg, this.tf.vuView,
            readback ? { querySet: this.qs, beginningOfPassWriteIndex: 0 } : null);
          first = false;
          flow = this.tf;
        }
      }
      const [ow, oh] = [this.hist[0].width, this.hist[0].height];
      this.pf.set([ow, oh, w0, h0, fw, fh, t, mode, opts.compare ? 1 : 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], o);
      dev.queue.writeBuffer(this.pb, 0, this.pf);
      const bg = this.bind('warp', [this.sampler, this.hist[fA.slot], this.hist[fB.slot],
        interp ? this.pyr[fA.slot][0] : this.dummy, interp ? this.pyr[fB.slot][0] : this.dummy,
        flow, stat, { buffer: this.pb, offset: SLOT, size: 80 }]);
      let ts = null;
      if (readback) ts = first ? { querySet: this.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : { querySet: this.qs, endOfPassWriteIndex: 1 };
      this.pass(enc, warpPipe, bg, view, ts);
      if (readback) {
        enc.resolveQuerySet(this.qs, 0, 2, this.qResolve, 0);
        enc.copyBufferToBuffer(this.qResolve, 0, readback, 0, 16);
      }
      dev.queue.submit([enc.finish()]);
      if (readback) {
        readback.mapAsync(GPUMapMode.READ).then(() => {
          const q = new BigUint64Array(readback.getMappedRange());
          const ms = Number(q[1] - q[0]) / 1e6;
          readback.unmap();
          if (ms > 0 && ms < 1000) this.presentMs = this.presentMs == null ? ms : this.presentMs * 0.9 + ms * 0.1;
        }).catch(() => {});
      }
      return true;
    }

    destroy() {
      this.release();
      this.dummy?.destroy();
      this.dummy = null;
      this.ub.destroy();
      this.pb.destroy();
      this.net?.destroy();
      this.net = null;
      if (this.ts) { this.qs.destroy(); this.qResolve.destroy(); this.qRead.forEach((b) => b.destroy()); }
    }
  }

  VU.FrameGen = FrameGen;
})();
