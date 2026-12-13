// Neural HDR engine on WebGPU: runs LiveGameEnhancer's grid network (shaders in
// src/shaders/itm.js) on a 256x144 thumbnail of the video, at most ~30 times
// a second, and keeps a time-smoothed bilateral grid in a 3D texture. The
// final pass (src/shaders/wgsl.js, NEURAL variant) slices that grid per pixel.
//
// Weights: models/itm/itm_grid.bin (fp16) + itm_grid.json, exported from
// LiveGameEnhancer's checkpoint by tools/export_itm_weights.py. The maths runs in
// f32 (about 45 M multiply-adds per run: well under a millisecond).
//
// Per device: weights, pipelines and activation buffers (shared by every
// overlay on the page; runs never overlap, the queue orders them). Per
// ItmRunner (one per backend / video): the smoothed grid and its texture.
(() => {
  const VU = (globalThis.__VU ||= {});
  const MANIFEST = 'models/itm/itm_grid.json';
  const RUN_INTERVAL_MS = 1000 / 30 - 3;  // "at most ~30 Hz", with slack for frame jitter
  const TAU = 0.12;                       // grid smoothing time constant, seconds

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
    const man = await fetch(assetURL(MANIFEST)).then((r) => {
      if (!r.ok) throw new Error(`could not load ${MANIFEST}: ${r.status}`);
      return r.json();
    });
    const binName = MANIFEST.replace(/\.json$/, '.bin');
    const bin = await fetch(assetURL(binName)).then((r) => {
      if (!r.ok) throw new Error(`could not load ${binName}: ${r.status}`);
      return r.arrayBuffer();
    });
    const h = new Uint16Array(bin);
    if (h.length !== man.count) throw new Error(`itm weights: expected ${man.count} values, got ${h.length}`);
    return { man, h };
  }

  // Shapes through the network, and the weights re-laid out so a thread
  // reads 4 output channels at once: W'[((ic*k + ky)*k + kx)*cout + oc],
  // then the bias; each block starts on a vec4.
  function plan(man, h) {
    const { TW, TH } = VU.ITM.SPEC;
    const L = man.layers.map((l) => ({ ...l }));
    const byRole = (r) => L.filter((l) => l.role === r);
    const out = (n, s) => Math.floor((n + 2 * 1 - 3) / s) + 1;
    let [w, hh] = [TW, TH];
    for (const l of byRole('down')) { l.iw = w; l.ih = hh; w = l.ow = out(w, l.stride); hh = l.oh = out(hh, l.stride); }
    const [fw, fh] = [w, hh];
    for (const l of byRole('local')) { l.iw = l.ow = fw; l.ih = l.oh = fh; }
    for (const l of byRole('glob_conv')) { l.iw = w; l.ih = hh; w = l.ow = out(w, l.stride); hh = l.oh = out(hh, l.stride); }
    const meanN = w * hh;
    for (const l of byRole('glob_fc')) { l.iw = l.ih = l.ow = l.oh = 1; }
    for (const l of byRole('head')) { l.iw = l.ow = fw; l.ih = l.oh = fh; }
    let total = 0;
    for (const l of L) total += l.cout * l.cin * l.k * l.k + l.cout;
    const W = new Float32Array(total);
    let off = 0;
    for (const l of L) {
      const { cout, cin, k } = l;
      l.wv = off / 4;
      for (let oc = 0; oc < cout; oc++) for (let ic = 0; ic < cin; ic++) for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
        W[off + ((ic * k + ky) * k + kx) * cout + oc] = halfToFloat(h[l.w + ((oc * cin + ic) * k + ky) * k + kx]);
      }
      off += cout * cin * k * k;
      l.bv = off / 4;
      for (let oc = 0; oc < cout; oc++) W[off + oc] = halfToFloat(h[l.b + oc]);
      off += cout;
    }
    return { L, W, meanN, fw, fh };
  }

  const nets = new WeakMap(); // device -> { promise, net, error }

  async function buildNet(device) {
    const { man, h } = await fetchModel();
    const { L, W, meanN, fw, fh } = plan(man, h);
    const { TW, TH, GW, GH, GD, NC } = VU.ITM.SPEC;
    if (fw !== GW || fh !== GH) throw new Error(`itm: network output ${fw}x${fh}, expected ${GW}x${GH}`);
    const S = GPUBufferUsage.STORAGE;
    const buf = (n, label, extra = 0) => device.createBuffer({ label, size: Math.max(16, n * 4), usage: S | extra });
    const weights = buf(W.length, 'itm weights', GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(weights, 0, W);
    const thumbBuf = buf(3 * TW * TH, 'itm thumb', GPUBufferUsage.COPY_SRC);
    const acts = new Map(); // layer name -> output buffer
    for (const l of L) acts.set(l.name, buf(l.cout * l.oh * l.ow, `itm ${l.name}`, GPUBufferUsage.COPY_SRC));
    const meanBuf = buf(64, 'itm mean');
    const comp = (code, label) => {
      const module = device.createShaderModule({ code, label });
      module.getCompilationInfo?.().then((info) => {
        for (const m of info.messages) if (m.type === 'error') console.error(`[VU] WGSL ${label} ${m.lineNum}:${m.linePos} ${m.message}`);
      });
      return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
    };
    const [thumbExt, thumbTex, smooth, meanPipe, ...convPipes] = await Promise.all([
      comp(VU.ITM.thumb('ext'), 'itm thumb ext'),
      comp(VU.ITM.thumb('tex'), 'itm thumb tex'),
      comp(VU.ITM.smooth(VU.ITM.gridFormat(device)), 'itm smooth'),
      comp(VU.ITM.mean(64, meanN), 'itm mean'),
      ...L.map((l) => comp(VU.ITM.conv(l, l.role === 'head'), `itm ${l.name}`)),
    ]);
    // Fixed dispatch list (everything after the thumbnail).
    const steps = [];
    const bg = (pipe, bufs) => device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })),
    });
    const of = (role) => L.map((l, i) => [l, convPipes[i]]).filter(([l]) => l.role === role);
    const add = (l, pipe, src, extra) => {
      const bufs = [weights, src, acts.get(l.name)].concat(extra ? [extra] : []);
      steps.push({ pipe, group: bg(pipe, bufs), wg: [Math.ceil(l.ow / 8), Math.ceil(l.oh / 8), l.cout / 4] });
      return acts.get(l.name);
    };
    let x = thumbBuf;
    for (const [l, p] of of('down')) x = add(l, p, x);
    const feat = x;
    let loc = feat;
    for (const [l, p] of of('local')) loc = add(l, p, loc);
    let g = feat;
    for (const [l, p] of of('glob_conv')) g = add(l, p, g);
    steps.push({ pipe: meanPipe, group: bg(meanPipe, [g, meanBuf]), wg: [1, 1, 1] });
    g = meanBuf;
    for (const [l, p] of of('glob_fc')) g = add(l, p, g);
    const [[headL, headP]] = of('head');
    x = add(headL, headP, loc, g);
    const gridNew = x;
    if (L.at(-1).cout !== NC * GD) throw new Error('itm: unexpected head size');
    return { device, man, L, thumbExt, thumbTex, smooth, steps, thumbBuf, gridNew, acts, weights };
  }

  function getNet(device) {
    let e = nets.get(device);
    if (!e) {
      e = { net: null, error: null };
      e.promise = buildNet(device).then((n) => { e.net = n; return n; }, (err) => {
        e.error = err;
        console.warn('[VU] neural HDR unavailable:', err.message);
        throw err;
      });
      e.promise.catch(() => {});
      nets.set(device, e);
    }
    return e;
  }

  class ItmRunner {
    constructor(device) {
      this.device = device;
      this.entry = null;    // loaded on first use
      const { GW, GH, GD, NC } = VU.ITM.SPEC;
      this.acc = device.createBuffer({ label: 'itm grid', size: GW * GH * GD * NC * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }); // COPY_DST: test/itm.js seeds it
      this.grid = device.createTexture({
        label: 'itm grid', size: [GW, GH, 3 * GD], dimension: '3d', format: VU.ITM.gridFormat(device),
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      this.ubuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.u = new Float32Array(4);
      this.have = false;
      this.lastRun = -1e9;
      this.ms = null;   // GPU time of a network run (timestamp queries), smoothed
      this.runs = 0;
    }

    // Starts loading on first call; true once the network can run.
    ready() { return !!(this.entry ||= getNet(this.device)).net; }
    failed() { return !!this.entry?.error; }
    whenReady() { return (this.entry ||= getNet(this.device)).promise; }

    // Start over: the next run replaces the grid (new video, tests).
    reset() { this.have = false; }

    // Encodes thumbnail + network + smoothing into its own compute pass, if
    // due (at most ~30 Hz). src: GPUExternalTexture (the video) or a
    // GPUTexture (tests). now: ms. ts: timestampWrites for the pass, or null.
    // Returns true when it ran.
    encode(enc, src, now, { force = false, ts = null } = {}) {
      const n = this.entry?.net;
      if (!n) return false;
      if (!force && this.have && now - this.lastRun < RUN_INTERVAL_MS) return false;
      const dt = this.have ? Math.min(1, Math.max(0, (now - this.lastRun) / 1000)) : 0;
      this.u[0] = dt; this.u[1] = TAU; this.u[2] = this.have ? 0 : 1; this.u[3] = 0;
      this.device.queue.writeBuffer(this.ubuf, 0, this.u);
      this.lastRun = now;
      this.have = true;
      this.runs++;

      const ext = typeof GPUExternalTexture !== 'undefined' && src instanceof GPUExternalTexture;
      const tp = ext ? n.thumbExt : n.thumbTex;
      const tbg = this.device.createBindGroup({
        layout: tp.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: ext ? src : src.createView() }, { binding: 1, resource: { buffer: n.thumbBuf } }],
      });
      if (!this.smoothBG || this.smoothNet !== n) {
        this.smoothNet = n;
        this.smoothBG = this.device.createBindGroup({
          layout: n.smooth.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: n.gridNew } },
            { binding: 1, resource: { buffer: this.acc } },
            { binding: 2, resource: this.grid.createView() },
            { binding: 3, resource: { buffer: this.ubuf } },
          ],
        });
      }
      const pass = enc.beginComputePass(ts ? { timestampWrites: ts } : undefined);
      pass.setPipeline(tp);
      pass.setBindGroup(0, tbg);
      pass.dispatchWorkgroups(VU.ITM.SPEC.TW, VU.ITM.SPEC.TH); // one workgroup per thumbnail pixel
      for (const s of n.steps) {
        pass.setPipeline(s.pipe);
        pass.setBindGroup(0, s.group);
        pass.dispatchWorkgroups(...s.wg);
      }
      pass.setPipeline(n.smooth);
      pass.setBindGroup(0, this.smoothBG);
      pass.dispatchWorkgroups(1);
      pass.end();
      return true;
    }

    noteMs(ms) {
      if (ms > 0 && ms < 1000) this.ms = this.ms == null ? ms : this.ms * 0.9 + ms * 0.1;
    }

    destroy() {
      this.acc.destroy();
      this.grid.destroy();
      this.ubuf.destroy();
    }
  }

  VU.ItmRunner = ItmRunner;
  VU.itmNet = (device) => getNet(device).promise; // tests: the per-device buffers
})();
