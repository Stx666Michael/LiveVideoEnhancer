// Neural HDR engine checks (see itm.html):
//  1. parity with LiveGameEnhancer's PyTorch code on the fixture frames: thumbnail,
//     grid, sliced + applied output, display mapping; grid smoothing;
//  2. GPU time of the network pass and of whole frames, classic vs. neural.
(async () => {
  const VU = globalThis.__VU;
  const q = new URLSearchParams(location.search);
  const rows = [];
  const check = (name, value, ok, note) => rows.push({ name, value, ok, note });
  const show = (extra = '') => {
    let html = '<table><tr><th>Check</th><th>Measured</th><th>Target</th><th></th></tr>';
    for (const r of rows) {
      html += `<tr><td>${r.name}</td><td>${r.value}</td><td>${r.note}</td>` +
        `<td class="${r.ok === null ? '' : r.ok ? 'pass' : 'fail'}">${r.ok === null ? '' : r.ok ? 'ok' : 'FAIL'}</td></tr>`;
    }
    document.getElementById('out').innerHTML = html + '</table>' + extra;
  };

  if (q.get('grid')) VU.itmGridFormat = q.get('grid'); // e.g. rgba16float: devices without float32-filterable
  const canvas = document.createElement('canvas');
  const b = await VU.WebGPUBackend.create(canvas);
  const dev = b.device;
  const runner = new VU.ItmRunner(dev);
  await runner.whenReady();
  const net = await VU.itmNet(dev);
  const { GW, GH, GD, NC, TW, TH } = VU.ITM.SPEC;

  async function readBuf(src, n) {
    const rb = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, rb, 0, n * 4);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return a;
  }
  async function pngPixels(url) {
    const bmp = await createImageBitmap(await (await fetch(url)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const c = new OffscreenCanvas(bmp.width, bmp.height);
    const g = c.getContext('2d');
    g.drawImage(bmp, 0, 0);
    return { w: bmp.width, h: bmp.height, data: g.getImageData(0, 0, bmp.width, bmp.height).data };
  }
  function rgbaTexture(w, h, data) {
    const t = dev.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    dev.queue.writeTexture({ texture: t }, data, { bytesPerRow: w * 4 }, [w, h]);
    return t;
  }
  async function run(tex, now, force = true) {
    const enc = dev.createCommandEncoder();
    runner.encode(enc, tex, now, { force });
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
  }
  // Net layout (c*GD + z, y, x) -> GPU layout ((z*GH + y)*GW + x)*NC + c.
  const toGpu = (g) => {
    const o = new Float32Array(GW * GH * GD * NC);
    for (let c = 0; c < NC; c++) for (let z = 0; z < GD; z++) for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      o[((z * GH + y) * GW + x) * NC + c] = g[((c * GD + z) * GH + y) * GW + x];
    }
    return o;
  };

  // Slice + apply + display mapping for a list of pixels, with the final pass's functions.
  const sliceCode = (mode) => `
const LUMW = vec3f(0.2126, 0.7152, 0.0722);
fn toLin(c: vec3f) -> vec3f {
  let a = max(c, vec3f(0.0));
  return select(pow((a + 0.055) / 1.055, vec3f(2.4)), a / 12.92, a <= vec3f(0.04045));
}
@group(0) @binding(0) var gridT: texture_3d<f32>;
@group(0) @binding(1) var<storage, read> px: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outp: array<vec4f>;
${mode === 'filter' ? '@group(0) @binding(3) var samp: sampler;' : ''}
${VU.ITM.sliceFns(mode)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = arrayLength(&px) / 2u;
  if (id.x >= n) { return; }
  let a = px[2u * id.x];
  let o = itmApply(px[2u * id.x + 1u].rgb, a.xy);
  outp[2u * id.x] = vec4f(o, 0.0);
  outp[2u * id.x + 1u] = vec4f(itmSoftClip(itmCompress(o, a.z), a.z), 0.0);
}`;
  const slicePipes = {};
  for (const mode of ['filter', 'exact']) {
    slicePipes[mode] = await dev.createComputePipelineAsync({
      layout: 'auto', compute: { module: dev.createShaderModule({ code: sliceCode(mode) }), entryPoint: 'main' },
    });
  }
  // mode 'filter': as the final pass does it (hardware trilinear); 'exact': f32 blend.
  async function slice(pixels, w, h, P, mode) {
    const slicePipe = slicePipes[mode];
    const inp = new Float32Array(pixels.length * 8);
    pixels.forEach((p, i) => {
      inp.set([(p.x + 0.5) / w, (p.y + 0.5) / h, P, 0, p.srgb[0] / 255, p.srgb[1] / 255, p.srgb[2] / 255, 0], i * 8);
    });
    const ib = dev.createBuffer({ size: inp.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(ib, 0, inp);
    const ob = dev.createBuffer({ size: inp.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(slicePipe);
    pass.setBindGroup(0, dev.createBindGroup({
      layout: slicePipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: runner.grid.createView() }, { binding: 1, resource: { buffer: ib } }, { binding: 2, resource: { buffer: ob } }]
        .concat(mode === 'filter' ? [{ binding: 3, resource: b.sampler }] : []),
    }));
    pass.dispatchWorkgroups(Math.ceil(pixels.length / 64));
    pass.end();
    dev.queue.submit([enc.finish()]);
    const r = await readBuf(ob, pixels.length * 8);
    ib.destroy(); ob.destroy();
    return r;
  }

  // ---------------- 1. Parity ----------------
  const fx = await (await fetch('fixtures/itm/fixture.json')).json();
  const P = fx.displayP;
  const textures = {};
  for (const cs of fx.cases) {
    const img = await pngPixels(`fixtures/itm/${cs.name}.png`);
    if (img.w !== cs.w || img.h !== cs.h) throw new Error(`${cs.name}: size ${img.w}x${img.h}`);
    let bad = 0;
    for (const p of cs.pixels) for (let k = 0; k < 3; k++) if (img.data[(p.y * img.w + p.x) * 4 + k] !== p.srgb[k]) bad++;
    if (bad) throw new Error(`${cs.name}: PNG decoded differently from the fixture (${bad} values)`);
    const tex = rgbaTexture(img.w, img.h, img.data);
    textures[cs.name] = { tex, img };

    runner.reset();
    await run(tex, 0);

    // Thumbnail (8-bit levels). Where an area's average is exactly halfway
    // between two levels (sum of levels / count ends in .5), f32 rounding
    // decides either way, in PyTorch as on the GPU; anything else must match.
    const th = await pngPixels(`fixtures/itm/${cs.name}_thumb.png`);
    const thumb = await readBuf(net.thumbBuf, 3 * TW * TH);
    let tMax = 0, tOff = 0, tTie = 0;
    for (let c = 0; c < 3; c++) for (let i = 0; i < TW * TH; i++) {
      const d = Math.abs((thumb[c * TW * TH + i] + 0.5) * 255 - th.data[i * 4 + c]);
      if (d <= 0.5) continue;
      const ox = i % TW, oy = Math.floor(i / TW);
      const x0 = Math.floor((ox * cs.w) / TW), x1 = Math.ceil(((ox + 1) * cs.w) / TW);
      const y0 = Math.floor((oy * cs.h) / TH), y1 = Math.ceil(((oy + 1) * cs.h) / TH);
      let S = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) S += img.data[(y * cs.w + x) * 4 + c];
      const n = (x1 - x0) * (y1 - y0);
      if (2 * (S % n) === n && d < 1.01) tTie++;
      else { tOff++; tMax = Math.max(tMax, d); }
    }
    check(`${cs.name} ${cs.w}×${cs.h}: thumbnail`, `${tOff} values differ${tTie ? ` (+ ${tTie} exact ties, ±1 level)` : ''}`,
      tOff === 0, 'same 8-bit values as make_thumb');

    // Grid, on PyTorch's own thumbnail (so a tie above doesn't count here).
    runner.reset();
    await run(rgbaTexture(TW, TH, th.data), 0);
    const grid = await readBuf(net.gridNew, NC * GD * GH * GW);
    let gMax = 0, gSum = 0;
    cs.grid.forEach((v, i) => { const d = Math.abs(grid[i] - v); gMax = Math.max(gMax, d); gSum += d; });
    const gRange = Math.max(...cs.grid.map(Math.abs));
    check(`${cs.name}: grid (96×9×16, |values| ≤ ${gRange.toFixed(1)})`,
      `max ${gMax.toExponential(2)}, mean ${(gSum / cs.grid.length).toExponential(2)}`,
      gMax <= 1.5 * cs.grid_fp16_weights_maxdiff + 1e-4,
      `PyTorch's own fp32 → fp16-weights difference: max ${cs.grid_fp16_weights_maxdiff.toExponential(2)}`);
    const acc = await readBuf(runner.acc, NC * GD * GH * GW);
    const gpu = toGpu(grid);
    const accMax = acc.reduce((m, v, i) => Math.max(m, Math.abs(v - gpu[i])), 0);
    check(`${cs.name}: smoothed grid after a reset = new grid (GPU layout)`, accMax.toExponential(2), accMax < 1e-6, '');

    // Sliced + applied, and mapped to a 4× display: end to end, from the
    // full frame (our own thumbnail).
    runner.reset();
    await run(tex, 0);
    const peakOut = Math.max(...cs.pixels.map((p) => Math.max(...p.out)));
    for (const mode of ['filter', 'exact']) {
      const r = await slice(cs.pixels, cs.w, cs.h, P, mode);
      let oMax = 0, oRel = 0, dMax = 0, worst = null;
      cs.pixels.forEach((p, i) => {
        for (let k = 0; k < 3; k++) {
          const e = Math.abs(r[i * 8 + k] - p.out[k]);
          const rel = e / Math.max(1, Math.abs(p.out[k]));
          if (rel > oRel) { oRel = rel; worst = p; }
          oMax = Math.max(oMax, e);
          dMax = Math.max(dMax, Math.abs(r[i * 8 + 4 + k] - p.display[k]));
        }
      });
      const how = mode === 'filter' ? `hardware trilinear, ${runner.grid.format} grid (as the final pass)` : 'f32 trilinear (reference)';
      check(`${cs.name}: output at ${cs.pixels.length} pixels, ${how} (linear, brightest ${peakOut.toFixed(2)}×)`,
        `max ${oMax.toExponential(2)} (relative ${oRel.toExponential(2)})`, oRel < 4e-3,
        `fp16 tolerance (< 0.4% of max(1, value))${worst ? `; worst at ${worst.x},${worst.y}` : ''}`);
      check(`${cs.name}: same on a ${P}× display (compress + soft clip), ${mode}`, `max ${dMax.toExponential(2)}`, dMax < 4e-3 * P, '');
    }
  }

  // Grid smoothing: GridStore's rule (tau 0.12 s; > 0.25 mean change replaces).
  {
    const expectBlend = async (label, tex, dtMs) => {
      const before = await readBuf(runner.acc, NC * GD * GH * GW);
      await run(tex, runner.lastRun + dtMs);
      const fresh = toGpu(await readBuf(net.gridNew, NC * GD * GH * GW));
      const after = await readBuf(runner.acc, NC * GD * GH * GW);
      let diff = 0, cnt = 0;
      for (let i = 0; i < fresh.length; i += 7) { diff += Math.abs(fresh[i] - before[i]); cnt++; }
      diff /= Math.floor(fresh.length / 7);
      const a = diff > 0.25 ? 1 : 1 - Math.exp(-dtMs / 1000 / 0.12);
      let e = 0;
      for (let i = 0; i < fresh.length; i++) e = Math.max(e, Math.abs(after[i] - (before[i] + (fresh[i] - before[i]) * a)));
      check(`Smoothing: ${label}`, `mean change ${diff.toFixed(3)} → α ${a.toFixed(3)}; error ${e.toExponential(2)}`, e < 1e-5,
        diff > 0.25 ? 'scene cut: replaced at once' : 'eased with τ = 0.12 s');
    };
    runner.reset();
    await run(textures.photo.tex, 0);
    const { img } = textures.photo;
    const dim = new Uint8ClampedArray(img.data);
    for (let i = 0; i < dim.length; i += 4) for (let k = 0; k < 3; k++) dim[i + k] = Math.round(dim[i + k] * 0.85);
    await expectBlend('photo → photo at 85% brightness, 33 ms later', rgbaTexture(img.w, img.h, dim), 33.3);
    await expectBlend('→ the dark scene, 33 ms later', textures.dark.tex, 33.3);
    await expectBlend('→ the bright scene, 33 ms later', textures.bright.tex, 33.3);
    const flat = (v) => rgbaTexture(64, 36, new Uint8Array(64 * 36 * 4).fill(v));
    await expectBlend('→ a black frame, 33 ms later', flat(0), 33.3);
    await expectBlend('→ a white frame, 33 ms later', flat(255), 33.3);
    // Model v2 keeps midtones as they are, so real scene changes rarely move
    // the grid past 0.25: shift the stored grid by 1 to reach the scene-cut rule.
    const held = await readBuf(runner.acc, NC * GD * GH * GW);
    dev.queue.writeBuffer(runner.acc, 0, held.map((v) => v + 1));
    await expectBlend('stored grid shifted by 1 → white frame, 33 ms later', flat(255), 33.3);
  }
  show();

  // ---------------- 2. GPU time ----------------
  if (!q.has('notime')) {
    if (!b.ts) {
      check('GPU timing', 'no timestamp-query on this device', null, '');
    } else {
      const qs = dev.createQuerySet({ type: 'timestamp', count: 2 });
      const qr = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const timeNet = async (makeSrc, n = 60) => {
        const ms = [];
        for (let i = 0; i < n; i++) {
          const src = makeSrc();
          const enc = dev.createCommandEncoder();
          runner.encode(enc, src.ext || src, performance.now(), { force: true, ts: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
          enc.resolveQuerySet(qs, 0, 2, qr, 0);
          const rb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          enc.copyBufferToBuffer(qr, 0, rb, 0, 16);
          dev.queue.submit([enc.finish()]);
          src.done?.();
          await rb.mapAsync(GPUMapMode.READ);
          const t = new BigUint64Array(rb.getMappedRange());
          ms.push(Number(t[1] - t[0]) / 1e6);
          rb.unmap(); rb.destroy();
        }
        ms.sort((x, y) => x - y);
        return { med: ms[ms.length >> 1], mean: ms.reduce((s, x) => s + x, 0) / ms.length };
      };
      const fmt = (r) => `median ${r.med.toFixed(2)} ms, mean ${r.mean.toFixed(2)} ms`;
      const photoCanvas = (w, h) => {
        const c = new OffscreenCanvas(w, h);
        const g = c.getContext('2d');
        const pi = textures.photo.img;
        const ic = new OffscreenCanvas(pi.w, pi.h);
        ic.getContext('2d').putImageData(new ImageData(pi.data, pi.w, pi.h), 0, 0);
        g.drawImage(ic, 0, 0, w, h);
        return c;
      };
      for (const [w, h] of [[1920, 1080], [3840, 2160]]) {
        const c = photoCanvas(w, h);
        const t = rgbaTexture(w, h, c.getContext('2d').getImageData(0, 0, w, h).data);
        check(`Network pass, ${w}×${h} rgba8 texture`, fmt(await timeNet(() => t)), null, 'thumbnail + 12 conv layers + smoothing');
        check(`Network pass, ${w}×${h} video frame (external texture)`, fmt(await timeNet(() => {
          const vf = new VideoFrame(c, { timestamp: 0 });
          return { ext: dev.importExternalTexture({ source: vf }), done: () => vf.close() };
        })), null, 'as in the extension; the thumbnail reads the video directly');
        show();
      }

      // Whole frames through the backend, true HDR, upscaling off. The
      // network is held (debug.itmHold) so this is pre + final alone; Classic
      // and Neural are interleaved in rounds so GPU clock changes hit both.
      const frames = async (o, c, outW, outH, n = 40) => {
        const fmtOut = b.supportsHdr ? 'rgba16float' : b.preferred;
        const target = dev.createTexture({ size: [outW, outH], format: fmtOut, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        b.gpuMs = null;
        for (let i = 0; i < n; i++) {
          const vf = new VideoFrame(c, { timestamp: i * 16667 });
          b.render(vf, { up: 'off', sharp: 0, tone: 2, peak: 4, headroom: 4, reach: 0.5, shaping: 0.5, boost: 0.15, wide: 0.5,
            lights: 0.5, strength: 0.5, compare: false, outW, outH, debugTarget: target, debug: { itmHold: true }, ...o });
          vf.close();
          await dev.queue.onSubmittedWorkDone();
        }
        await new Promise((r) => setTimeout(r, 30));
        target.destroy();
        return { gpu: b.gpuMs, engine: b.hdrEngine };
      };
      const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
      for (const [w, h, ow, oh] of [[1920, 1080, 1920, 1080], [1920, 1080, 3840, 2160], [3840, 2160, 3840, 2160]]) {
        const c = photoCanvas(w, h);
        const cl = [], ne = [];
        let engine = null;
        for (let r = 0; r < 5; r++) {
          cl.push((await frames({ engine: 'classic' }, c, ow, oh)).gpu);
          const x = await frames({ engine: 'neural' }, c, ow, oh);
          ne.push(x.gpu);
          engine = x.engine;
        }
        check(`Frame ${w}×${h} → ${ow}×${oh}: Classic / Neural without the network pass`,
          `${med(cl).toFixed(2)} / ${med(ne).toFixed(2)} ms`, engine === 'neural',
          'GPU time per frame: pre + (classic: analysis) + final; median of 5 interleaved rounds');
        show();
      }
      if (!b.supportsHdr) check('Note', 'no extended-range canvas here: final pass wrote SDR', null, '');
    }
  }
  show();
  window.__rows = rows;
  window.__done = true;
})().catch((e) => { document.getElementById('out').textContent = 'Error: ' + e.message; window.__error = e.message; console.error(e); });
