// Measures the SDR->HDR stage on generated scenes. See hdr.html.
// ?engine=neural measures the neural engine (src/gpu/itm.js) instead.
(async () => {
  const VU = globalThis.__VU;
  const engine = new URLSearchParams(location.search).get('engine') === 'neural' ? 'neural' : 'classic';
  const W = 960, H = 540;
  const cv = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
  const out = cv(W, H);
  const b = await VU.WebGPUBackend.create(out);
  if (!b.supportsHdr) throw new Error('This browser/screen has no extended-range canvas: true HDR cannot be measured here.');
  if (engine === 'neural') await b.itm.whenReady();
  document.querySelector('h1').textContent += ` · ${engine} engine`;
  const dev = b.device;
  const target = dev.createTexture({ size: [W, H], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const base = { up: 'off', sharp: 0, tone: 2, peak: 4, headroom: 4, reach: 0.5, shaping: 0.5, boost: 0.15, wide: 0.5, lights: 0.5, strength: 0.5, compare: false, outW: W, outH: H, debugTarget: target, engine };

  const half = (h) => {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return s * m * 2 ** -24;
    if (e === 31) return m ? NaN : s * Infinity;
    return s * (1 + m / 1024) * 2 ** (e - 15);
  };
  const dec = (v) => { const a = Math.abs(v); return Math.sign(v) * (a <= 0.04045 ? a / 12.92 : ((a + 0.055) / 1.055) ** 2.4); };
  async function read() {
    const bpr = Math.ceil((W * 8) / 256) * 256;
    const buf = dev.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow: bpr }, [W, H]);
    dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const u16 = new Uint16Array(buf.getMappedRange().slice(0));
    buf.unmap(); buf.destroy();
    const stride = bpr / 2;
    // Linear Display-P3 luminance per pixel.
    const Y = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * stride + x * 4;
      Y[y * W + x] = 0.2290 * dec(half(u16[i])) + 0.6917 * dec(half(u16[i + 1])) + 0.0793 * dec(half(u16[i + 2]));
    }
    return Y;
  }
  async function render(scene, extra = {}, frames = 12) {
    let Y;
    for (let f = 0; f < frames; f++) {
      const c = typeof scene === 'function' ? scene(f) : scene;
      const vf = new VideoFrame(c, { timestamp: f * 33333 });
      // Static scenes: no carry-over of the scene average from the previous test.
      b.render(vf, { ...base, ...extra, debug: { resetScene: true, ...(extra.debug || {}) } });
      vf.close();
      if (f === frames - 1) Y = await read();
      else await dev.queue.onSubmittedWorkDone();
    }
    return Y;
  }
  const lin = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  const ylin = ([r, g, b2]) => 0.2126 * lin(r / 255) + 0.7152 * lin(g / 255) + 0.0722 * lin(b2 / 255);
  const avg = (Y, x0, y0, x1, y1) => { let s = 0, n = 0; for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { s += Y[y * W + x]; n++; } return s / n; };
  const maxIn = (Y, x0, y0, x1, y1) => { let m = 0; for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) m = Math.max(m, Y[y * W + x]); return m; };

  const rows = [];
  let Y;
  const check = (name, value, ok, note) => rows.push({ name, value, ok, note });

  const scene = (draw) => { const c = cv(W, H); const g = c.getContext('2d'); draw(g); return c; };

  // ---- 1. Midtones and skin (dark room, nothing bright).
  Y = await render(scene((g) => {
    g.fillStyle = '#141414'; g.fillRect(0, 0, W, H);
    [64, 96, 128, 153].forEach((v, i) => { g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(20 + i * 70, 20, 60, 60); });
    [[232, 180, 154], [198, 136, 99], [141, 85, 36]].forEach((c, i) => { g.fillStyle = `rgb(${c})`; g.fillRect(20 + i * 70, 100, 60, 60); });
  }));
  ['64', '96', '128', '153'].forEach((v, i) => {
    const inY = ylin([+v, +v, +v]); const o = avg(Y, 30 + i * 70, 30, 70 + i * 70, 70);
    check(`Grey ${v}/255: gain`, (o / inY).toFixed(3), Math.abs(o / inY - 1) < 0.03, 'stays 1.0');
  });
  [[232, 180, 154], [198, 136, 99], [141, 85, 36]].forEach((c, i) => {
    const inY = ylin(c); const o = avg(Y, 30 + i * 70, 110, 70 + i * 70, 150);
    check(`Skin rgb(${c}): gain`, (o / inY).toFixed(3), o / inY < 1.10, 'faces should not glow (unprotected, the lightest would get ~1.8×)');
  });

  // ---- 2. A small light in a dark scene reaches the peak.
  Y = await render(scene((g) => {
    g.fillStyle = '#141414'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#fff'; g.beginPath(); g.arc(480, 270, 3, 0, Math.PI * 2); g.fill();
  }));
  const small = maxIn(Y, 470, 260, 490, 280);
  check('6 px light in a dark scene: peak', small.toFixed(2) + '×', small > 0.85 * Math.min(base.peak, base.headroom) * 0.95, `≈ peak ${base.peak}×, eased into the display max (${base.headroom}×)`);

  // ---- 3. A big white area (a page, a sky) stays modest.
  Y = await render(scene((g) => { g.fillStyle = '#303030'; g.fillRect(0, 0, W, H); g.fillStyle = '#fff'; g.fillRect(480, 0, 480, 540); }));
  const bigC = avg(Y, 680, 200, 760, 340), bigRim = avg(Y, 484, 200, 492, 340);
  check('Half-frame white area', bigC.toFixed(2) + '×', bigC <= 0.55 * base.peak, '≈ half of peak or less');
  for (const [label, dbg] of [['ours', {}], ['plain bilinear maps', { plainMaps: true }]]) {
    Y = await render(scene((g) => { g.fillStyle = '#303030'; g.fillRect(0, 0, W, H); g.fillStyle = '#fff'; g.fillRect(480, 0, 480, 540); }), { debug: dbg });
    const c = avg(Y, 680, 200, 760, 340), rim = avg(Y, 482, 200, 490, 340);
    check(`White area rim vs. middle, ${label}`, `${(rim / c).toFixed(3)}`, label === 'ours' ? Math.abs(rim / c - 1) < 0.06 : true, 'edges should not glow (1.0 = even; shaping dims rims of blown-out areas slightly)');
  }

  // ---- 4. A lamp vs. a white object of the same size.
  Y = await render(scene((g) => {
    g.fillStyle = '#121212'; g.fillRect(0, 0, 480, H);
    g.fillStyle = '#c0c0c0'; g.fillRect(480, 0, 480, H);
    g.fillStyle = '#fff';
    g.beginPath(); g.arc(240, 270, 40, 0, Math.PI * 2); g.fill();
    g.beginPath(); g.arc(720, 270, 40, 0, Math.PI * 2); g.fill();
  }));
  const lamp = avg(Y, 230, 260, 250, 280), shirt = avg(Y, 710, 260, 730, 280);
  check('Lamp on dark vs. white disc on light grey', `${lamp.toFixed(2)}× vs ${shirt.toFixed(2)}×`, lamp > shirt * 1.15, 'lights brighter than white objects');

  // ---- 5. Halo: a light-grey band running up to a big white block.
  for (const [label, dbg] of [['ours', {}], ['plain bilinear maps', { plainMaps: true }]]) {
    Y = await render(scene((g) => { g.fillStyle = '#202020'; g.fillRect(0, 0, W, H); g.fillStyle = '#fff'; g.fillRect(700, 0, 260, 540); g.fillStyle = 'rgb(215,215,215)'; g.fillRect(0, 250, 700, 40); }), { debug: dbg });
    const far = avg(Y, 40, 255, 120, 285), near = avg(Y, 640, 255, 698, 285);
    check(`Grey band near vs. far from white, ${label}`, `${(near / far).toFixed(3)}`, true, 'same object, ideally same gain');
  }

  // ---- 6. Flicker: a 12 px light drifting 0.37 px per frame near a bright
  // floor. Its centre is always pure white, so any change in the centre's
  // output comes from the analysis maps, not from the light's own edges.
  for (const [label, dbg] of [['ours', {}], ['plain bilinear maps', { plainMaps: true }]]) {
    const vals = [];
    for (let f = -30; f < 40; f++) {   // 30 warm-up frames: let the scene average settle
      const cx = 300 + Math.max(0, f) * 0.37;
      const c = scene((g) => { g.fillStyle = '#101010'; g.fillRect(0, 0, W, H); g.fillStyle = '#e6e6e6'; g.fillRect(0, 380, W, 160); g.fillStyle = '#fff'; g.beginPath(); g.arc(cx, 300, 6, 0, Math.PI * 2); g.fill(); });
      const vf = new VideoFrame(c, { timestamp: (f + 30) * 33333 });
      b.render(vf, { ...base, debug: dbg }); vf.close();
      const Yf = await read();
      const x0 = Math.round(cx);
      if (f >= 0) vals.push(avg(Yf, x0 - 1, 299, x0 + 2, 302));
    }
    const m = vals.reduce((a, x) => a + x, 0) / vals.length;
    const sd = Math.sqrt(vals.reduce((a, x) => a + (x - m) ** 2, 0) / vals.length);
    check(`Flicker of a moving light, ${label}`, `${(100 * sd / m).toFixed(2)}% (mean ${m.toFixed(2)}×)`, label !== 'ours' || sd / m < 0.02, '< 2% frame to frame');
  }

  // ---- 7. Banding in a bright gradient: residual from a smooth curve.
  for (const [label, dbg] of [['deband + dither on', {}], ['off', { noDeband: true }]]) {
    Y = await render(scene((g) => { const gr = g.createLinearGradient(0, 0, W, 0); gr.addColorStop(0, 'rgb(170,190,215)'); gr.addColorStop(1, 'rgb(250,252,255)'); g.fillStyle = gr; g.fillRect(0, 0, W, H); }), { debug: dbg });
    const col = [];
    for (let x = 0; x < W; x++) col.push(avg(Y, x, 200, x + 1, 340));
    let se = 0, n = 0;
    for (let x = 40; x < W - 40; x++) { let s2 = 0; for (let k = -30; k <= 30; k++) s2 += col[x + k]; const d = col[x] - s2 / 61; se += d * d; n++; }
    const rms = Math.sqrt(se / n);
    const mean = col.reduce((a, x) => a + x, 0) / col.length;
    check(`Banding (staircase) in a bright gradient, ${label}`, `${(1000 * rms / mean).toFixed(2)}‰ of brightness`, true, 'lower = smoother');
  }

  let html = '<table><tr><th>Check</th><th>Measured</th><th>Target</th><th></th></tr>';
  for (const r of rows) html += `<tr><td>${r.name}</td><td>${r.value}</td><td>${r.note}</td><td class="${r.ok ? 'pass' : 'fail'}">${r.ok ? 'ok' : 'FAIL'}</td></tr>`;
  document.getElementById('out').innerHTML = html + '</table>';
  if (engine === 'neural' && b.hdrEngine !== 'neural') throw new Error('the neural engine did not run');
  window.__rows = rows;
  window.__done = true;
})().catch((e) => { document.getElementById('out').textContent = 'Error: ' + e.message; window.__error = e.message; console.error(e); });
