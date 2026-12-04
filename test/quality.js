// Measures upscaling quality on generated scenes. See quality.html.
(async () => {
  const VU = globalThis.__VU;
  if (new URLSearchParams(location.search).has('f32')) VU.cnnF16 = false;
  const W = 1920, H = 1080;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // Comparison-only network variants: the bilinear-colour shift (as other
  // upscalers do) instead of chroma-from-luma, and Anime4K M without it.
  VU.NETS.fsrcnnx16_shift = { ...VU.NETS.fsrcnnx16, cfl: false, shift: true, label: 'FSRCNNX 16 (bilinear colour)' };
  VU.NETS.a4kM_raw = { ...VU.NETS.a4kM, cfl: false, label: 'Anime4K M (no CfL)' };

  // ---------- scenes (ground truth, 1920x1080) ----------
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

  function canvas(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }

  function textScene() {
    const c = canvas(W, H), g = c.getContext('2d');
    g.fillStyle = '#1d232b'; g.fillRect(0, 0, W, H);
    g.fillStyle = '#f2f2f2';
    let y = 60;
    for (const px of [14, 18, 22, 28, 36, 48]) {
      g.font = `${px}px Georgia, serif`;
      g.fillText('Sphinx of black quartz, judge my vow. 0123456789 &%$', 40, y);
      g.font = `bold ${px}px Helvetica, sans-serif`;
      g.fillText('The quick brown fox jumps over the lazy dog', 40, y + px + 6);
      y += 2 * px + 30;
    }
    const cx = 1560, cy = 300, R = 220;
    for (let i = 0; i < 60; i++) {
      g.beginPath(); g.moveTo(cx, cy);
      g.arc(cx, cy, R, (i * 2 * Math.PI) / 60, ((i + 0.5) * 2 * Math.PI) / 60);
      g.closePath(); g.fillStyle = i % 2 ? '#0d0d0d' : '#f0f0f0'; g.fill();
    }
    g.strokeStyle = '#d8d8d8';
    for (let i = 0; i < 40; i++) { g.lineWidth = 1 + (i % 3); g.beginPath(); g.moveTo(1250 + i * 16, 620); g.lineTo(1320 + i * 16, 1040); g.stroke(); }
    g.fillStyle = '#e74c3c'; g.fillRect(40, 900, 300, 120);
    g.fillStyle = '#2ecc71'; g.fillRect(360, 900, 300, 120);
    g.fillStyle = '#3498db'; g.fillRect(680, 900, 300, 120);
    g.fillStyle = '#fff'; g.font = 'bold 40px Helvetica'; g.fillText('RED  GREEN  BLUE', 120, 975);
    return c;
  }

  function photoScene() {
    // Multi-octave value noise ("natural" texture), sky gradient, soft shapes.
    const c = canvas(W, H), g = c.getContext('2d');
    const img = g.createImageData(W, H);
    const grid = (n) => { const a = new Float32Array((n + 2) * (n + 2)); for (let i = 0; i < a.length; i++) a[i] = rnd(); return a; };
    const oct = [[8, 0.5], [24, 0.25], [72, 0.15], [216, 0.07], [540, 0.03]].map(([n, amp]) => ({ n, amp, g: grid(n) }));
    const smooth = (t) => t * t * (3 - 2 * t);
    const noise = (x, y) => {
      let v = 0;
      for (const o of oct) {
        const fx = x * o.n, fy = y * o.n, ix = Math.floor(fx), iy = Math.floor(fy);
        const tx = smooth(fx - ix), ty = smooth(fy - iy), N = o.n + 2;
        const a = o.g[iy * N + ix], b = o.g[iy * N + ix + 1], c2 = o.g[(iy + 1) * N + ix], d = o.g[(iy + 1) * N + ix + 1];
        v += o.amp * (a + (b - a) * tx + (c2 - a) * ty + (a - b - c2 + d) * tx * ty);
      }
      return v;
    };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        const n = noise(x / W, y / W);
        const ground = y > H * 0.42;
        const r = ground ? 60 + 150 * n : 120 + 80 * (y / H) + 30 * n;
        const gg = ground ? 70 + 120 * n * n : 160 + 60 * (y / H) + 20 * n;
        const b = ground ? 40 + 60 * n : 220 - 40 * (y / H);
        img.data[i] = r; img.data[i + 1] = gg; img.data[i + 2] = b; img.data[i + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    // Some crisp objects: a building edge, a sign, branches.
    g.fillStyle = '#c9c2b4'; g.fillRect(1300, 180, 420, 520);
    g.fillStyle = '#4a5866';
    for (let r = 0; r < 6; r++) for (let k = 0; k < 4; k++) g.fillRect(1330 + k * 100, 210 + r * 80, 60, 50);
    g.strokeStyle = '#2d2a25';
    for (let i = 0; i < 30; i++) {
      g.lineWidth = 1 + rnd() * 3;
      g.beginPath(); const x0 = 100 + rnd() * 900; g.moveTo(x0, 450);
      g.bezierCurveTo(x0 + rnd() * 200 - 100, 300, x0 + rnd() * 300 - 150, 200, x0 + rnd() * 400 - 200, 60 + rnd() * 100); g.stroke();
    }
    g.fillStyle = '#ffd400'; g.fillRect(600, 640, 360, 140);
    g.fillStyle = '#111'; g.font = 'bold 56px Helvetica'; g.fillText('SLOW', 690, 730);
    return c;
  }

  function animeScene() {
    const c = canvas(W, H), g = c.getContext('2d');
    const sky = g.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#6fb6ff'); sky.addColorStop(0.6, '#cfe8ff'); sky.addColorStop(1, '#fff3e0');
    g.fillStyle = sky; g.fillRect(0, 0, W, H);
    g.fillStyle = '#7ec850'; g.beginPath(); g.moveTo(0, 820); g.quadraticCurveTo(700, 700, W, 860); g.lineTo(W, H); g.lineTo(0, H); g.fill();
    g.lineJoin = 'round';
    const outline = (w) => { g.lineWidth = w; g.strokeStyle = '#2a1e1e'; g.stroke(); };
    // Face
    g.fillStyle = '#ffe0cc'; g.beginPath(); g.ellipse(960, 520, 230, 280, 0, 0, Math.PI * 2); g.fill(); outline(5);
    // Hair strands
    g.fillStyle = '#5b3a8c';
    g.beginPath(); g.moveTo(700, 480);
    for (let i = 0; i <= 10; i++) g.quadraticCurveTo(720 + i * 52, 160 + (i % 2) * 60, 740 + i * 52, 300 + (i % 2) * 120);
    g.lineTo(1230, 470); g.quadraticCurveTo(960, 150, 700, 480); g.fill(); outline(4);
    g.strokeStyle = '#3b2160'; g.lineWidth = 2;
    for (let i = 0; i < 14; i++) { g.beginPath(); g.moveTo(760 + i * 30, 230); g.quadraticCurveTo(780 + i * 30, 330, 770 + i * 28, 420); g.stroke(); }
    // Eyes
    for (const ex of [870, 1050]) {
      g.fillStyle = '#fff'; g.beginPath(); g.ellipse(ex, 540, 50, 62, 0, 0, Math.PI * 2); g.fill(); outline(4);
      g.fillStyle = '#2f7fd8'; g.beginPath(); g.ellipse(ex, 552, 34, 46, 0, 0, Math.PI * 2); g.fill();
      g.fillStyle = '#123'; g.beginPath(); g.ellipse(ex, 556, 16, 22, 0, 0, Math.PI * 2); g.fill();
      g.fillStyle = '#fff'; g.beginPath(); g.arc(ex - 12, 530, 9, 0, Math.PI * 2); g.fill();
    }
    g.strokeStyle = '#2a1e1e'; g.lineWidth = 3; g.beginPath(); g.moveTo(930, 680); g.quadraticCurveTo(960, 700, 990, 680); g.stroke();
    // Speech bubble with text
    g.fillStyle = '#fff'; g.beginPath(); g.ellipse(1520, 230, 300, 120, 0, 0, Math.PI * 2); g.fill(); outline(4);
    g.fillStyle = '#222'; g.font = 'bold 34px "Comic Sans MS", sans-serif'; g.fillText('Upscale me, senpai!', 1340, 245);
    return c;
  }

  // ---------- metrics ----------
  function lumaOf(data) {
    const y = new Float32Array(data.length / 4);
    for (let i = 0; i < y.length; i++) y[i] = 0.2126 * data[i * 4] + 0.7152 * data[i * 4 + 1] + 0.0722 * data[i * 4 + 2];
    return y;
  }
  function psnr(a, b, w, h, border = 16) {
    let se = 0, n = 0;
    for (let y = border; y < h - border; y++) for (let x = border; x < w - border; x++) { const d = a[y * w + x] - b[y * w + x]; se += d * d; n++; }
    return 10 * Math.log10((255 * 255) / (se / n));
  }
  function ssim(a, b, w, h, border = 16) {
    const C1 = (0.01 * 255) ** 2, C2 = (0.03 * 255) ** 2;
    let s = 0, n = 0;
    for (let y = border; y + 8 <= h - border; y += 4) {
      for (let x = border; x + 8 <= w - border; x += 4) {
        let ma = 0, mb = 0;
        for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) { ma += a[(y + j) * w + x + i]; mb += b[(y + j) * w + x + i]; }
        ma /= 64; mb /= 64;
        let va = 0, vb = 0, cov = 0;
        for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
          const da = a[(y + j) * w + x + i] - ma, db = b[(y + j) * w + x + i] - mb;
          va += da * da; vb += db * db; cov += da * db;
        }
        va /= 63; vb /= 63; cov /= 63;
        s += ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2)); n++;
      }
    }
    return s / n;
  }
  // Colour error: mean abs chroma difference (Cb/Cr-like), x100.
  function chromaErr(da, db, w, h, border = 16) {
    let e = 0, n = 0;
    for (let y = border; y < h - border; y++) for (let x = border; x < w - border; x++) {
      const i = (y * w + x) * 4;
      const ya = 0.2126 * da[i] + 0.7152 * da[i + 1] + 0.0722 * da[i + 2];
      const yb = 0.2126 * db[i] + 0.7152 * db[i + 1] + 0.0722 * db[i + 2];
      e += Math.abs((da[i] - ya) - (db[i] - yb)) + Math.abs((da[i + 2] - ya) - (db[i + 2] - yb)); n++;
    }
    return e / n;
  }

  // ---------- running the real pipeline ----------
  const out = canvas(W, H);
  const backend = await VU.WebGPUBackend.create(out);
  const read = (c) => { const t = canvas(c.width, c.height); const g = t.getContext('2d'); g.drawImage(c, 0, 0); return g.getImageData(0, 0, c.width, c.height).data; };

  async function waitNet(key) {
    for (let i = 0; i < 300 && !backend.cnn.ready(key); i++) {
      if (backend.cnn.failed(key)) throw new Error(`network ${key} failed`);
      await sleep(50);
    }
  }

  const base = { tone: 0, sharp: 0, peak: 4, headroom: 4, reach: 0.5, shaping: 0.5, boost: 0, wide: 0, lights: 0.5, strength: 0, compare: false };
  async function run(low, m, outW, outH) {
    if (m.net) await waitNet(m.net);
    out.width = outW; out.height = outH;
    const vf = new VideoFrame(low, { timestamp: 0 });
    backend.render(vf, { ...base, ...m, outW, outH });
    vf.close();
    const d = read(out);
    if (m.net && backend.used.method !== 'cnn') throw new Error(`${m.net} did not run (${backend.used.method})`);
    return d;
  }

  const METHODS = [
    ['Bilinear (browser)', { up: 'off' }],
    ['Catmull-Rom', { up: 'perf' }],
    ['EASU (FSR 1)', { up: 'easu' }],
    ['EASU + cleanup', { up: 'easuQ' }],
    ['FSRCNNX 8', { up: 'cnn', net: 'fsrcnnx8', netFallback: 'easuQ' }],
    ['FSRCNNX 16, bilinear colour (reference-style)', { up: 'cnn', net: 'fsrcnnx16_shift', netFallback: 'easuQ' }],
    ['FSRCNNX 16 + chroma-from-luma (ours)', { up: 'cnn', net: 'fsrcnnx16', netFallback: 'easuQ' }],
    ['Anime4K M, no CfL', { up: 'cnn', net: 'a4kM_raw', netFallback: 'easuA' }],
    ['Anime4K M + CfL (ours)', { up: 'cnn', net: 'a4kM', netFallback: 'easuA' }],
    ['Anime4K M + Restore', { up: 'cnn', net: 'a4kMr', netFallback: 'easuA' }],
  ];

  // Exact area-average downscale by an integer factor (deterministic, unlike
  // the browser's canvas scaling, which changes path between calls).
  const shrink = (src, w, h) => {
    const f = Math.round(src.width / w);
    const sd = src.getContext('2d').getImageData(0, 0, src.width, src.height).data;
    const c = canvas(w, h); const g = c.getContext('2d'); const img = g.createImageData(w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let r = 0, gg = 0, b = 0;
      for (let j = 0; j < f; j++) for (let i = 0; i < f; i++) { const k = ((y * f + j) * src.width + x * f + i) * 4; r += sd[k]; gg += sd[k + 1]; b += sd[k + 2]; }
      const o = (y * w + x) * 4, n = f * f; img.data[o] = r / n; img.data[o + 1] = gg / n; img.data[o + 2] = b / n; img.data[o + 3] = 255;
    }
    g.putImageData(img, 0, 0); return c;
  };
  const scenes = [['Text & lines', textScene()], ['Photo-like', photoScene()], ['Anime', animeScene()]];
  window.__q = { shrink, run, psnr, ssim, lumaOf, chromaErr, canvas, scenes, backend, out, read, W, H };
  if (new URLSearchParams(location.search).has('noauto')) { window.__done = true; document.getElementById('out').textContent = 'Helpers ready (noauto).'; return; }
  const results = {};
  let html = '';

  // Optional real photographs (test/local/0..5.png, not in the repository):
  // tiled 3x2 into one 1536x1020 image.
  const photos = await Promise.all([0, 1, 2, 3, 4, 5].map((i) => new Promise((res) => {
    const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = `local/${i}.png`;
  })));
  if (photos.every(Boolean)) {
    const c = canvas(1536, 1020), g = c.getContext('2d');
    photos.forEach((im, i) => g.drawImage(im, (i % 3) * 512, Math.floor(i / 3) * 510, 512, 512));
    scenes.push(['Real photos', c]);
  }

  for (const [sname, hi] of scenes) {
    const SW = hi.width, SH = hi.height;
    const truth = hi.getContext('2d').getImageData(0, 0, SW, SH).data;
    const ty = lumaOf(truth);
    const rows = [];
    const score = (scale, name, d) => {
      const y = lumaOf(d);
      rows.push({ scale, name, psnr: psnr(ty, y, SW, SH), ssim: ssim(ty, y, SW, SH), chroma: chromaErr(truth, d, SW, SH) });
    };
    // 2x
    const low2 = shrink(hi, SW / 2, SH / 2);
    for (const [mname, m] of METHODS) score('2x', mname, await run(low2, m, SW, SH));
    // 3x: ours (network 2x + EASU) vs reference-style (network 2x, then bilinear to 3x).
    const low3 = shrink(hi, SW / 3, SH / 3);
    for (const [mname, m] of [['Bilinear (browser)', { up: 'off' }], ['EASU (FSR 1)', { up: 'easu' }],
      ['FSRCNNX 16 + CfL + EASU', { up: 'cnn', net: 'fsrcnnx16', netFallback: 'easuQ', stage2: 'easu' }],
      ['FSRCNNX 16 + CfL + Catmull-Rom', { up: 'cnn', net: 'fsrcnnx16', netFallback: 'easuQ', stage2: 'catmull' }],
      ['Anime4K M + CfL + EASU', { up: 'cnn', net: 'a4kM', netFallback: 'easuA', stage2: 'easu' }],
      ['Anime4K M + CfL + Catmull-Rom', { up: 'cnn', net: 'a4kM', netFallback: 'easuA', stage2: 'catmull' }]]) {
      score('3x', mname, await run(low3, m, SW, SH));
    }
    {
      await run(low3, { up: 'cnn', net: 'fsrcnnx16_shift', netFallback: 'easuQ' }, (SW / 3) * 2, (SH / 3) * 2);
      const mid = canvas(out.width, out.height); mid.getContext('2d').drawImage(out, 0, 0);
      const big = canvas(SW, SH); const g = big.getContext('2d'); g.imageSmoothingQuality = 'low'; g.drawImage(mid, 0, 0, SW, SH);
      score('3x', 'FSRCNNX 16, bilinear colour + bilinear to 3x (reference-style)', g.getImageData(0, 0, SW, SH).data);
    }
    results[sname] = rows;
    for (const scale of ['2x', '3x']) {
      const rs = rows.filter((r) => r.scale === scale);
      const bp = Math.max(...rs.map((r) => r.psnr)), bs = Math.max(...rs.map((r) => r.ssim)), bc = Math.min(...rs.map((r) => r.chroma));
      html += `<h2 style="font-size:14px">${sname}, ${scale}</h2><table><tr><th>Method</th><th>PSNR dB</th><th>SSIM</th><th>Colour error</th></tr>`;
      for (const r of rs) {
        html += `<tr><td>${r.name}</td><td class="${r.psnr === bp ? 'best' : ''}">${r.psnr.toFixed(2)}</td>` +
          `<td class="${r.ssim === bs ? 'best' : ''}">${r.ssim.toFixed(4)}</td><td class="${r.chroma === bc ? 'best' : ''}">${r.chroma.toFixed(3)}</td></tr>`;
      }
      html += '</table>';
    }
    document.getElementById('out').innerHTML = html + '<p>Running…</p>';
  }
  document.getElementById('out').innerHTML = html;
  window.__results = results;
  window.__done = true;
})().catch((e) => {
  document.getElementById('out').textContent = 'Error: ' + e.message;
  window.__error = e.message;
  console.error(e);
});
