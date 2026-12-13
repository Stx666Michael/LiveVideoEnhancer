// Neural motion for frame generation on WebGPU: runs LiveGameEnhancer's
// FlowNet (shaders in src/shaders/flownet.js) on 512x288 copies of the
// frames, as compute passes in the frame generator's command encoder. Its
// vectors and occlusion feed the block-matching search (src/shaders/flow.js),
// which refines them at full working resolution.
//
// Weights: models/flownet/flownet.bin (fp16) + flownet.json, exported from
// LiveGameEnhancer's checkpoint by tools/export_flownet_weights.py. The maths
// runs in f32.
//
// Per device: weights, pipelines and the scratch buffers of one run (shared
// by every overlay on the page; the queue orders runs). Per FlowNetRunner
// (one per frame generator): each history slot's encoder features, so a
// frame's encoder runs once and is reused for the next pair, and the output
// textures.
(() => {
  const VU = (globalThis.__VU ||= {});
  const MANIFEST = 'models/flownet/flownet.json';
  const S = () => VU.FLOWNET.SPEC;

  const halfToFloat = (() => {
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
      t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
    return (h) => t[h];
  })();

  const assetURL = (p) => (VU.assetURL ? VU.assetURL(p)
    : typeof chrome !== 'undefined' && chrome.runtime?.getURL ? chrome.runtime.getURL(p) : (VU.assetBase || '') + p);

  async function fetchModel() {
    const get = async (name, kind) => {
      const r = await fetch(assetURL(name));
      if (!r.ok) throw new Error(`could not load ${name}: ${r.status}`);
      return r[kind]();
    };
    const man = await get(MANIFEST, 'json');
    const h = new Uint16Array(await get(MANIFEST.replace(/\.json$/, '.bin'), 'arrayBuffer'));
    if (h.length !== man.count) throw new Error(`flownet weights: expected ${man.count} values, got ${h.length}`);
    return { man, h };
  }

  // Level sizes: 1 = 1/2 (256x144) .. 4 = 1/16 (32x18).
  const lvl = (k) => [S().IW >> k, S().IH >> k];

  // The graph: each conv with its input size, sources (channel counts, in
  // concatenation order) and residual. Wiring of buffers is in buildNet.
  function layerPlan(man) {
    const by = Object.fromEntries(man.layers.map((l) => [l.name, { ...l }]));
    const r = man.radii, sq = (x) => (2 * x + 1) ** 2;
    const set = (name, k, srcs, add = false) => {
      const l = by[name];
      const [iw, ih] = k === 0 ? [S().IW, S().IH] : lvl(k);
      l.iw = iw; l.ih = ih;
      l.ow = Math.floor((iw - 1) / l.stride) + 1; l.oh = Math.floor((ih - 1) / l.stride) + 1;
      l.srcs = srcs; l.add = add;
      // Register blocking and input-channel split per layer size, measured
      // on an Apple M-series GPU with test/flownet.html?profile (VU.flownetBlock: tests).
      const area = l.ow * l.oh;
      const blk = VU.flownetBlock?.(l)
        || (area >= 9216 ? { px: l.cin >= 128 ? 4 : 2, ob: 4, ks: 1 }   // 1/4 level and larger
          : area >= 2304 ? { px: 2, ob: 4, ks: 2 }                       // 1/8
            : { px: 2, ob: 2, ks: 4 });                                  // 1/16
      l.px = blk.px;
      l.ks = blk.ks || 1;
      l.ob = Math.min(blk.ob, Math.ceil(l.cout / 4));
      l.coutP = Math.ceil(l.cout / (4 * l.ob)) * 4 * l.ob;
      if (srcs.reduce((a, b) => a + b, 0) !== l.cin) throw new Error(`flownet ${name}: inputs ${srcs} != ${l.cin}`);
    };
    set('e1a', 0, [3]); set('e1b', 1, [16]);
    set('e2a', 1, [16]); set('e2b', 2, [32]);
    set('e3a', 2, [32]); set('e3b', 3, [48]);
    set('e4a', 3, [48]); set('e4b', 4, [64]);
    set('d4a', 4, [sq(r.l4), 64, 64]); set('d4b', 4, [96]); set('d4c', 4, [96]); set('h4', 4, [64]);
    set('d3a', 3, [64, 4, sq(r.l3), 48, 48]); set('d3b', 3, [64]); set('h3', 3, [48], true);
    set('d2a', 2, [48, 4, sq(r.l2), 32, 32]); set('d2b', 2, [48]); set('h2', 2, [32]);
    return by;
  }

  // Weights re-laid out so a thread reads 4 output channels at once:
  // W'[((ic*9 + ky*3 + kx)*coutP + oc)], then the bias (coutP, zero padded).
  function packWeights(L, h) {
    let total = 0;
    for (const l of Object.values(L)) total += l.coutP * l.cin * 9 + l.coutP;
    const W = new Float32Array(total);
    let off = 0;
    for (const l of Object.values(L)) {
      const { cout, coutP, cin } = l;
      l.wv = off / 4;
      for (let oc = 0; oc < cout; oc++) for (let ic = 0; ic < cin; ic++) for (let k = 0; k < 9; k++) {
        W[off + (ic * 9 + k) * coutP + oc] = halfToFloat(h[l.w + (oc * cin + ic) * 9 + k]);
      }
      off += coutP * cin * 9;
      l.bv = off / 4;
      for (let oc = 0; oc < cout; oc++) W[off + oc] = halfToFloat(h[l.b + oc]);
      off += coutP;
    }
    return W;
  }

  const nets = new WeakMap(); // device -> { promise, net, error }

  async function buildNet(device) {
    const { man, h } = await fetchModel();
    const L = layerPlan(man);
    const W = packWeights(L, h);
    const F = VU.FLOWNET;
    const ST = GPUBufferUsage.STORAGE;
    const buf = (n, label) => device.createBuffer({ label, size: Math.max(16, n * 4), usage: ST | GPUBufferUsage.COPY_SRC });
    const weights = device.createBuffer({ label: 'flownet weights', size: W.byteLength, usage: ST | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(weights, 0, W);
    const comp = (code, label) => {
      const module = device.createShaderModule({ code, label });
      module.getCompilationInfo?.().then((info) => {
        for (const m of info.messages) if (m.type === 'error') console.error(`[VU] WGSL ${label} ${m.lineNum}:${m.linePos} ${m.message}`);
      });
      return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
    };
    const r = man.radii;
    const [l2, l3, l4] = [lvl(2), lvl(3), lvl(4)];
    const names = Object.keys(L);
    const [thumb, n2, n3, n4, c2, c3, c4, ux4, uf4, ux3, uf3, out, ...convs] = await Promise.all([
      comp(F.thumb(), 'flownet thumb'),
      comp(F.norm(32, ...l2), 'flownet norm2'), comp(F.norm(48, ...l3), 'flownet norm3'), comp(F.norm(64, ...l4), 'flownet norm4'),
      comp(F.corr(32, ...l2, r.l2), 'flownet corr2'), comp(F.corr(48, ...l3, r.l3), 'flownet corr3'), comp(F.corr(64, ...l4, r.l4), 'flownet corr4'),
      comp(F.up2(64, ...l4, 1), 'flownet up x4'), comp(F.up2(4, ...l4, 2), 'flownet up flow4'),
      comp(F.up2(48, ...l3, 1), 'flownet up x3'), comp(F.up2(4, ...l3, 2), 'flownet up flow3'),
      comp(F.out(), 'flownet out'),
      ...names.map((n) => comp(F.conv(L[n]), `flownet ${n}`)),
    ]);
    const pipes = { thumb, n2, n3, n4, c2, c3, c4, ux4, uf4, ux3, uf3, out };
    names.forEach((n, i) => { pipes[n] = convs[i]; });
    // Scratch for one run (encoder of one frame, decoder of one pair).
    const px = ([w, hh]) => w * hh;
    const sq = (x) => (2 * x + 1) ** 2;
    const t = {
      input: buf(3 * S().IW * S().IH, 'flownet input'),
      e1a: buf(16 * px(lvl(1)), 'flownet e1a'), e1b: buf(16 * px(lvl(1)), 'flownet e1b'),
      e2a: buf(32 * px(l2), 'flownet e2a'), e3a: buf(48 * px(l3), 'flownet e3a'), e4a: buf(64 * px(l4), 'flownet e4a'),
      c4: buf(sq(r.l4) * px(l4), 'flownet c4'), d4a: buf(96 * px(l4), 'flownet d4a'), d4b: buf(96 * px(l4), 'flownet d4b'),
      x4: buf(64 * px(l4), 'flownet x4'), f4: buf(4 * px(l4), 'flownet flow4'),
      ux4: buf(64 * px(l3), 'flownet up x4'), uf4: buf(4 * px(l3), 'flownet up flow4'),
      c3: buf(sq(r.l3) * px(l3), 'flownet c3'), d3a: buf(64 * px(l3), 'flownet d3a'),
      x3: buf(48 * px(l3), 'flownet x3'), f3: buf(4 * px(l3), 'flownet flow3'),
      ux3: buf(48 * px(l2), 'flownet up x3'), uf3: buf(4 * px(l2), 'flownet up flow3'),
      c2: buf(sq(r.l2) * px(l2), 'flownet c2'), d2a: buf(48 * px(l2), 'flownet d2a'),
      x2: buf(32 * px(l2), 'flownet x2'), o: buf(6 * px(l2), 'flownet o'),
    };
    return { device, man, L, pipes, weights, t, buf };
  }

  function getNet(device) {
    let e = nets.get(device);
    if (!e) {
      e = { net: null, error: null };
      e.promise = buildNet(device).then((n) => { e.net = n; return n; }, (err) => {
        e.error = err;
        console.warn('[VU] neural frame-generation motion unavailable:', err.message);
        throw err;
      });
      e.promise.catch(() => {});
      nets.set(device, e);
    }
    return e;
  }

  let texIds = 0;

  class FlowNetRunner {
    constructor(device, { timestamps = false, profile = false } = {}) {
      this.device = device;
      this.entry = null;    // loaded on first use
      this.slots = null;    // per history slot: encoder features + norms
      this.groups = new Map();
      const tex = (label) => {
        const tx = device.createTexture({
          label, size: [S().OW, S().OH], format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        tx.vuId = `n${++texIds}`;
        tx.vuView = tx.createView();
        return tx;
      };
      this.flow = tex('flownet flow');   // A->B xy, B->A xy, 512-px units
      this.occ = tex('flownet occ');     // occlusion logits A, B
      this.ms = null;
      this.runs = 0;
      this.profile = profile;   // tests: each step in its own pass, timed (this.prof: name -> ms)
      this.prof = null;
      if (timestamps) {
        this.qs = device.createQuerySet({ type: 'timestamp', count: profile ? 128 : 2 });
        this.qResolve = device.createBuffer({ size: profile ? 1024 : 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.qRead = [0, 1, 2].map(() => device.createBuffer({ size: profile ? 1024 : 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      }
    }

    // Starts loading on first call; true once the network can run.
    ready() { return !!(this.entry ||= getNet(this.device)).net; }
    failed() { return !!this.entry?.error; }
    whenReady() { return (this.entry ||= getNet(this.device)).promise; }

    slot(i) {
      const n = this.entry.net;
      if (!this.slots) {
        const [l2, l3, l4] = [2, 3, 4].map(lvl);
        const px = ([w, h]) => w * h;
        this.slots = [0, 1, 2].map((k) => ({
          f2: n.buf(32 * px(l2), `flownet f2.${k}`), f3: n.buf(48 * px(l3), `flownet f3.${k}`), f4: n.buf(64 * px(l4), `flownet f4.${k}`),
          n2: n.buf(px(l2), `flownet n2.${k}`), n3: n.buf(px(l3), `flownet n3.${k}`), n4: n.buf(px(l4), `flownet n4.${k}`),
        }));
      }
      return this.slots[i];
    }

    group(pipe, key, bufs) {
      let g = this.groups.get(key);
      if (!g) {
        g = this.device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: bufs.map((b, i) => ({ binding: i, resource: b instanceof GPUTextureView ? b : b.vuView || { buffer: b } })),
        });
        this.groups.set(key, g);
      }
      return g;
    }

    // Encodes, in one compute pass: the encoder for the frame in history slot
    // `slot` (src: its texture, sRGB-encoded, any size), then, when pairSlot
    // (the previous frame's slot) is given, the decoder for that pair, which
    // writes this.flow / this.occ. Returns true when the decoder ran.
    encode(enc, src, slot, pairSlot = null) {
      const n = this.entry?.net;
      if (!n) return false;
      const { L, pipes: P, t, weights: Wt } = n;
      const B = this.slot(slot);
      const steps = [];
      const run = (pipe, key, bufs, wgs, name = key.split('|')[0]) => steps.push({ name, pipe, group: this.group(pipe, key, bufs), wg: wgs });
      const conv = (name, key, srcs, dst, add) => {
        const l = L[name];
        run(P[name], `${name}|${key}`, [Wt, ...srcs, dst, ...(add ? [add] : [])],
          [Math.ceil(l.ow / (8 * l.px)), Math.ceil(l.oh / (8 / l.ks)), l.coutP / (4 * l.ob)]);
      };
      const wg = ([w, h]) => [Math.ceil(w / 8), Math.ceil(h / 8), 1];
      const srcView = src.vuView || src.createView();
      // Encoder (this frame).
      steps.push({
        name: 'thumb', pipe: P.thumb, wg: [S().IW / 8, S().IH / 8, 1],
        group: this.device.createBindGroup({
          layout: P.thumb.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: srcView }, { binding: 1, resource: { buffer: t.input } }],
        }),
      });
      conv('e1a', '', [t.input], t.e1a); conv('e1b', '', [t.e1a], t.e1b);
      conv('e2a', '', [t.e1b], t.e2a); conv('e2b', slot, [t.e2a], B.f2);
      conv('e3a', slot, [B.f2], t.e3a); conv('e3b', slot, [t.e3a], B.f3);
      conv('e4a', slot, [B.f3], t.e4a); conv('e4b', slot, [t.e4a], B.f4);
      run(P.n2, `n2|${slot}`, [B.f2, B.n2], wg(lvl(2)));
      run(P.n3, `n3|${slot}`, [B.f3, B.n3], wg(lvl(3)));
      run(P.n4, `n4|${slot}`, [B.f4, B.n4], wg(lvl(4)));
      let ran = false;
      if (pairSlot != null && pairSlot !== slot) {
        const A = this.slot(pairSlot);
        const k = `${pairSlot}>${slot}`;
        // 1/16
        run(P.c4, `c4|${k}`, [A.f4, B.f4, A.n4, B.n4, t.c4], [...wg(lvl(4)).slice(0, 2), 2 * n.man.radii.l4 + 1]);
        conv('d4a', k, [t.c4, A.f4, B.f4], t.d4a); conv('d4b', '', [t.d4a], t.d4b);
        conv('d4c', '', [t.d4b], t.x4); conv('h4', '', [t.x4], t.f4);
        // 1/8
        run(P.ux4, 'ux4', [t.x4, t.ux4], wg(lvl(3)));
        run(P.uf4, 'uf4', [t.f4, t.uf4], wg(lvl(3)));
        run(P.c3, `c3|${k}`, [A.f3, B.f3, A.n3, B.n3, t.c3], [...wg(lvl(3)).slice(0, 2), 2 * n.man.radii.l3 + 1]);
        conv('d3a', k, [t.ux4, t.uf4, t.c3, A.f3, B.f3], t.d3a); conv('d3b', '', [t.d3a], t.x3);
        conv('h3', '', [t.x3], t.f3, t.uf4);
        // 1/4
        run(P.ux3, 'ux3', [t.x3, t.ux3], wg(lvl(2)));
        run(P.uf3, 'uf3', [t.f3, t.uf3], wg(lvl(2)));
        run(P.c2, `c2|${k}`, [A.f2, B.f2, A.n2, B.n2, t.c2], [...wg(lvl(2)).slice(0, 2), 2 * n.man.radii.l2 + 1]);
        conv('d2a', k, [t.ux3, t.uf3, t.c2, A.f2, B.f2], t.d2a); conv('d2b', '', [t.d2a], t.x2);
        conv('h2', '', [t.x2], t.o);
        run(P.out, 'out', [t.o, t.uf3, this.flow.vuView, this.occ.vuView], [S().OW / 8, S().OH / 8, 1]);
        ran = true;
        this.runs++;
      }
      const readback = this.qs ? this.qRead.find((b) => b.mapState === 'unmapped') : null;
      if (this.profile && readback) {
        steps.forEach((st, i) => {
          const pass = enc.beginComputePass({ timestampWrites: { querySet: this.qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
          pass.setPipeline(st.pipe); pass.setBindGroup(0, st.group); pass.dispatchWorkgroups(...st.wg);
          pass.end();
        });
        enc.resolveQuerySet(this.qs, 0, 2 * steps.length, this.qResolve, 0);
        enc.copyBufferToBuffer(this.qResolve, 0, readback, 0, 16 * steps.length);
        if (ran) { this.pendingRead = readback; this.profSteps = steps.map((st) => st.name); }
      } else {
        const pass = enc.beginComputePass(readback
          ? { timestampWrites: { querySet: this.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
        for (const st of steps) { pass.setPipeline(st.pipe); pass.setBindGroup(0, st.group); pass.dispatchWorkgroups(...st.wg); }
        pass.end();
        if (readback) {
          enc.resolveQuerySet(this.qs, 0, 2, this.qResolve, 0);
          enc.copyBufferToBuffer(this.qResolve, 0, readback, 0, 16);
          if (ran) { this.pendingRead = readback; this.profSteps = null; }
        }
      }
      return ran;
    }

    // Call after submitting the encoder that encode() wrote to: reads the
    // decoder run's GPU time (timestamp queries) into this.ms, smoothed.
    collect() {
      const rb = this.pendingRead;
      if (!rb) return;
      this.pendingRead = null;
      const names = this.profSteps;
      rb.mapAsync(GPUMapMode.READ).then(() => {
        const q = new BigUint64Array(rb.getMappedRange());
        let ms = 0;
        if (names) {
          this.prof ||= {};
          names.forEach((n, i) => {
            const d = Number(q[2 * i + 1] - q[2 * i]) / 1e6;
            ms += d;
            this.prof[n] = this.prof[n] == null ? d : this.prof[n] * 0.9 + d * 0.1;
          });
        } else ms = Number(q[1] - q[0]) / 1e6;
        rb.unmap();
        if (ms > 0 && ms < 1000) this.ms = this.ms == null ? ms : this.ms * 0.9 + ms * 0.1;
      }).catch(() => {});
    }

    destroy() {
      this.flow.destroy();
      this.occ.destroy();
      for (const s of this.slots || []) for (const b of Object.values(s)) b.destroy();
      if (this.qs) { this.qs.destroy(); this.qResolve.destroy(); this.qRead.forEach((b) => b.destroy()); }
    }
  }

  VU.FlowNetRunner = FlowNetRunner;
  VU.flowNet = (device) => getNet(device).promise; // tests: the per-device buffers
})();
