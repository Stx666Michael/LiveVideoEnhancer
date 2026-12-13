// Measures frame generation on generated scenes. See framegen.html.
// Each scene is drawn at 4x its frame rate; every 4th drawing is fed to the
// real backend (upscaling and HDR off, so only frame generation differs) and
// the in-between drawings are the ground truth for t = 1/4, 1/2, 3/4.
(async () => {
  const VU = globalThis.__VU;
  const q = new URLSearchParams(location.search);
  const W = 1280, H = 720, FPS = 24, SUB = 4;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const $out = document.getElementById('out');
  const canvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };

  // ---------- textures ----------
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  function photoTexture(w, h, tint) {
    const c = canvas(w, h), g = c.getContext('2d');
    const img = g.createImageData(w, h);
    const grid = (n) => { const a = new Float32Array((n + 2) * (n + 2)); for (let i = 0; i < a.length; i++) a[i] = rnd(); return a; };
    const oct = [[6, 0.45], [20, 0.25], [64, 0.16], [180, 0.09], [420, 0.05]].map(([n, amp]) => ({ n, amp, g: grid(n) }));
    const sm = (t) => t * t * (3 - 2 * t);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let v = 0;
        for (const o of oct) {
          const fx = (x / w) * o.n, fy = (y / w) * o.n, ix = Math.floor(fx), iy = Math.floor(fy);
          const tx = sm(fx - ix), ty = sm(fy - iy), N = o.n + 2;
          const a = o.g[iy * N + ix], b = o.g[iy * N + ix + 1], c2 = o.g[(iy + 1) * N + ix], d = o.g[(iy + 1) * N + ix + 1];
          v += o.amp * (a + (b - a) * tx + (c2 - a) * ty + (a - b - c2 + d) * tx * ty);
        }
        const i = (y * w + x) * 4;
        img.data[i] = (40 + 190 * v) * tint[0]; img.data[i + 1] = (40 + 190 * v) * tint[1]; img.data[i + 2] = (40 + 190 * v) * tint[2]; img.data[i + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    // Crisp structure: window grid, poles, a sign.
    g.fillStyle = '#d9d2c4'; g.fillRect(w * 0.55, h * 0.15, w * 0.25, h * 0.45);
    g.fillStyle = '#3c4a58';
    for (let r = 0; r < 6; r++) for (let k = 0; k < 5; k++) g.fillRect(w * 0.56 + k * w * 0.048, h * 0.17 + r * h * 0.07, w * 0.03, h * 0.045);
    g.strokeStyle = '#1d1a16';
    for (let i = 0; i < 24; i++) { g.lineWidth = 2 + (i % 4); g.beginPath(); g.moveTo(80 + i * 70, h); g.lineTo(100 + i * 72, h * 0.62); g.stroke(); }
    g.fillStyle = '#c0392b'; g.fillRect(w * 0.1, h * 0.2, 260, 90);
    g.fillStyle = '#fff'; g.font = 'bold 44px Helvetica, sans-serif'; g.fillText('STATION 42', w * 0.1 + 12, h * 0.2 + 62);
    return c;
  }
  const tex1 = photoTexture(2560, 1440, [1, 0.92, 0.8]);
  // A different place: other noise, and its buildings mirrored and upside down.
  const tex2 = (() => {
    const t = photoTexture(2560, 1440, [0.75, 0.9, 1.05]);
    const c = canvas(t.width, t.height), g = c.getContext('2d');
    g.translate(t.width, t.height); g.scale(-1, -1); g.drawImage(t, 0, 0);
    return c;
  })();

  function star(g, cx, cy, R, ang) {
    g.save(); g.translate(cx, cy); g.rotate(ang);
    for (let i = 0; i < 36; i++) {
      g.beginPath(); g.moveTo(0, 0);
      g.arc(0, 0, R, (i * 2 * Math.PI) / 36, ((i + 0.5) * 2 * Math.PI) / 36);
      g.closePath(); g.fillStyle = i % 2 ? '#111' : '#eee'; g.fill();
    }
    g.restore();
  }
  const pan = (g, tex, x, y, sw = W, sh = H) => g.drawImage(tex, x, y, sw, sh, 0, 0, W, H);
  const subtitle = (g) => {
    g.font = 'bold 34px Helvetica, sans-serif'; g.lineWidth = 6; g.strokeStyle = '#000'; g.fillStyle = '#fff';
    const s = 'Static subtitles must stay crisp over moving video';
    g.strokeText(s, 170, 655); g.fillText(s, 170, 655);
  };

  // tau in seconds; real frames at tau = k / FPS.
  const SCENES = [
    { name: 'Slow pan (8 px/frame)', draw: (g, tau) => pan(g, tex1, 300 + 192 * tau, 200 + 48 * tau) },
    { name: 'Fast pan (40 px/frame)', draw: (g, tau) => pan(g, tex1, 300 + 960 * tau, 200 + 120 * tau) },
    { name: 'Rotating star', draw: (g, tau) => { pan(g, tex1, 400, 300); star(g, 640, 360, 220, 1.2 * tau); } },
    {
      name: 'Occlusion (disc over pan)',
      draw: (g, tau) => {
        pan(g, tex1, 300 + 120 * tau, 200);
        const x = 300 + 720 * tau;
        g.save(); g.beginPath(); g.arc(x, 380, 150, 0, Math.PI * 2); g.clip();
        g.drawImage(tex2, 1500 - x, 600, W, H, 0, 0, W, H);
        g.restore();
        g.lineWidth = 4; g.strokeStyle = '#111'; g.beginPath(); g.arc(x, 380, 150, 0, Math.PI * 2); g.stroke();
      },
    },
    {
      // A small textured ball crossing a slow pan fast (60 px/frame): coarse
      // levels blur it into the background, so the search alone loses it.
      name: 'Small fast ball (60 px/frame)',
      draw: (g, tau) => {
        pan(g, tex1, 300 + 120 * tau, 200);
        const x = 640 + 1440 * tau, y = 420 - 240 * tau;
        g.save(); g.beginPath(); g.arc(x, y, 45, 0, Math.PI * 2); g.clip();
        g.drawImage(tex2, 1500 - x, 600 - y, W, H, 0, 0, W, H);
        g.restore();
      },
    },
    { name: 'Subtitles over fast pan', draw: (g, tau) => { pan(g, tex1, 300 + 600 * tau, 200); subtitle(g); }, region: [150, 610, 1130, 670] },
    {
      name: 'Fade to black',
      draw: (g, tau) => { pan(g, tex1, 300 + 240 * tau, 200); g.fillStyle = `rgba(0,0,0,${Math.min(1, Math.max(0, 0.3 + 2.5 * tau))})`; g.fillRect(0, 0, W, H); },
    },
    { name: 'Scene cut', cut: true, draw: (g, tau) => pan(g, tau < 0.5 / FPS ? tex1 : tex2, 300 + 192 * tau, 200) },
  ];

  // ---------- metrics ----------
  const lumaOf = (d) => { const y = new Float32Array(d.length / 4); for (let i = 0; i < y.length; i++) y[i] = 0.2126 * d[i * 4] + 0.7152 * d[i * 4 + 1] + 0.0722 * d[i * 4 + 2]; return y; };
  function psnr(a, b, rect = [16, 16, W - 16, H - 16]) {
    let se = 0, n = 0;
    for (let y = rect[1]; y < rect[3]; y++) for (let x = rect[0]; x < rect[2]; x++) { const d = a[y * W + x] - b[y * W + x]; se += d * d; n++; }
    return se === 0 ? 99 : 10 * Math.log10((255 * 255) / (se / n));
  }

  // ---------- pipeline ----------
  const out = canvas(W, H);
  const backend = await VU.WebGPUBackend.create(out);
  if (!backend.fg) throw new Error('frame generation not loaded');
  const reader = canvas(W, H).getContext('2d', { willReadFrequently: true });
  const read = () => { reader.drawImage(out, 0, 0); return reader.getImageData(0, 0, W, H).data; };
  const base = { up: 'off', tone: 0, sharp: 0, peak: 4, headroom: 4, reach: 0.5, shaping: 0.5, boost: 0, wide: 0, lights: 0.5, strength: 0, compare: false };

  async function ready(tier, engine = 'search') {
    backend.fg.engine = engine;
    if (engine === 'neural') {
      backend.fg.netRunner();
      await backend.fg.net.whenReady();
    }
    for (let i = 0; i < 400; i++) {
      if (backend.fg.ensure(tier, backend.format)) return;
      if (backend.fg.failed) throw new Error('frame generation shaders failed to compile (see console)');
      await sleep(25);
    }
    throw new Error('frame generation pipelines never became ready');
  }
  function feed(src, m, tier, outW = W, outH = H, engine = 'search') {
    const vf = new VideoFrame(src, { timestamp: Math.round(m * 1e6) });
    backend.render(vf, { ...base, outW, outH, fg: { tier, engine, m, maxGap: 1 } });
    vf.close();
    if (!backend.fgLive) throw new Error('frame generation did not run');
  }
  const draw = (scene, tau) => { const c = canvas(W, H); scene.draw(c.getContext('2d'), tau); return c; };
  const TIERS = VU.FG_TIERS.map((t, i) => [t.name, i]).reverse();
  if (q.get('tier')) TIERS.splice(0, TIERS.length, ...TIERS.filter(([n]) => n.toLowerCase() === q.get('tier')));
  // Motion engines: block matching alone, and with FlowNet (?engine=search|neural for one).
  const ENGINES = q.get('engine') ? [q.get('engine')] : ['search', 'neural'];
  const RUNS = TIERS.flatMap(([tname, tier]) => ENGINES.map((e) => [tname + (e === 'neural' ? ' + Neural' : ''), tier, e]));

  // Debug: read a frame-generation texture (rg16float / rgba16float) back.
  const h2f = (h) => {
    const sg = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    if (e === 0) return sg * 6.103515625e-5 * (f / 1024);
    if (e === 31) return f ? NaN : sg * Infinity;
    return sg * 2 ** (e - 15) * (1 + f / 1024);
  };
  async function readTex(t) {
    const dev = backend.device, ch = t.format.startsWith('rg16') ? 2 : 4;
    const bpr = Math.ceil((t.width * ch * 2) / 256) * 256;
    const buf = dev.createBuffer({ size: bpr * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow: bpr }, [t.width, t.height]);
    dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const u = new Uint16Array(buf.getMappedRange().slice(0));
    buf.unmap(); buf.destroy();
    const d = new Float32Array(t.width * t.height * ch);
    for (let y = 0; y < t.height; y++) for (let x = 0; x < t.width * ch; x++) d[y * t.width * ch + x] = h2f(u[(y * bpr) / 2 + x]);
    return { w: t.width, h: t.height, ch, d };
  }
  // Tuning: mean PSNR of one scene / tier at t = 1/4, 1/2, 3/4 (VU.FG_TUNING
  // can be changed live between calls).
  async function score(si, tier, engine = 'search') {
    const sc = SCENES[si];
    const tr = {};
    for (const k of [-4, 0, 1, 2, 3, 4]) tr[k] = draw(sc, k / (FPS * SUB));
    await ready(tier, engine);
    backend.fg.reset();
    for (const k of [-4, 0, 4]) feed(tr[k], 1 + k / (FPS * SUB), tier, W, H, engine);
    const fr = backend.fg.frames;
    let sum = 0, reg = 0;
    for (const p of [1, 2, 3]) {
      backend.present(fr[1].seq, fr[2].seq, p / 4);
      const ref = lumaOf((sc.cut ? (p < 2 ? tr[0] : tr[4]) : tr[p]).getContext('2d').getImageData(0, 0, W, H).data);
      const y = lumaOf(read());
      sum += psnr(ref, y);
      if (sc.region) reg += psnr(ref, y, sc.region);
    }
    return sc.region ? `${(sum / 3).toFixed(1)}(sub ${(reg / 3).toFixed(1)})` : +(sum / 3).toFixed(1);
  }
  window.__fg = { backend, SCENES, feed, draw, ready, read, readTex, lumaOf, psnr, score, W, H, FPS, SUB };
  if (q.has('noauto')) { $out.textContent = 'Helpers ready (noauto).'; window.__done = true; return; }
  const results = {};
  let html = '';
  const PH = [1, 2, 3];
  for (const scene of SCENES) {
    const truth = {};
    for (const k of [-4, 0, 1, 2, 3, 4]) truth[k] = draw(scene, k / (FPS * SUB));
    const ty = {};
    for (const k of Object.keys(truth)) ty[k] = lumaOf(truth[k].getContext('2d').getImageData(0, 0, W, H).data);
    const rows = [];
    // Baselines.
    // Without frame generation the real frame stays up until the next one;
    // for the cut, the right answer is the nearest real frame (A before t=1/2).
    const rep = PH.map((p) => (p < 2 || (!scene.cut && p === 2) ? ty[0] : ty[4]));
    const blend = PH.map((p) => { const t = p / 4, y = new Float32Array(W * H); for (let i = 0; i < y.length; i++) y[i] = ty[0][i] * (1 - t) + ty[4][i] * t; return y; });
    const ref = (p) => (scene.cut ? (p < 2 ? ty[0] : ty[4]) : ty[p]);
    const row = (name, ys) => {
      const r = { name, psnr: PH.map((p, i) => psnr(ref(p), ys[i])) };
      if (scene.region) r.region = PH.map((p, i) => psnr(ref(p), ys[i], scene.region));
      rows.push(r);
    };
    row('Repeat (no frame generation)', rep);
    if (!scene.cut) row('Blend (cross-fade)', blend);
    for (const [tname, tier, engine] of RUNS) {
      await ready(tier, engine);
      backend.fg.reset();
      for (const k of [-4, 0, 4]) feed(truth[k], 1 + k / (FPS * SUB), tier, W, H, engine);
      if (engine === 'neural' && !backend.fg.netUsed) throw new Error('the network did not run on the pair');
      const fr = backend.fg.frames;
      const A = fr[fr.length - 2], B = fr[fr.length - 1];
      const ys = PH.map((p) => { backend.present(A.seq, B.seq, p / 4); return lumaOf(read()); });
      row(tname, ys);
    }
    results[scene.name] = rows;
    const hasR = !!scene.region;
    html += `<h2>${scene.name}${scene.cut ? ' (score: equal to the nearest real frame)' : ''}</h2><table><tr><th>Method</th>` +
      PH.map((p) => `<th>t=${p}/4</th>`).join('') + '<th>mean</th>' + (hasR ? '<th>subtitle area</th>' : '') + '</tr>';
    const means = rows.map((r) => r.psnr.reduce((a, b) => a + b) / 3);
    const best = Math.max(...means);
    rows.forEach((r, i) => {
      html += `<tr><td>${r.name}</td>${r.psnr.map((v) => `<td>${v.toFixed(2)}</td>`).join('')}` +
        `<td class="${means[i] === best ? 'best' : ''}">${means[i].toFixed(2)}</td>` +
        (hasR ? `<td>${(r.region.reduce((a, b) => a + b) / 3).toFixed(2)}</td>` : '') + '</tr>';
    });
    html += '</table>';
    $out.innerHTML = html + '<p>Running…</p>';
    await sleep(0);
  }

  // ---------- timing: 1080p source -> 4K output ----------
  if (!q.has('notime')) {
    const SW = 1920, SH = 1080, OW = 3840, OH = 2160;
    out.width = OW; out.height = OH;
    const scene = SCENES[1];
    const srcs = [0, 1, 2, 3].map((k) => { const c = canvas(SW, SH); const g = c.getContext('2d'); g.scale(SW / W, SH / H); scene.draw(g, k / FPS); return c; });
    const timing = [];
    for (const [tname, tier, engine] of RUNS) {
      await ready(tier, engine);
      backend.fg.reset();
      backend.flowMs = null; backend.fg.presentMs = null; backend.gpuMs = null;
      if (backend.fg.net) backend.fg.net.ms = null;
      let m = 10;
      for (let i = 0; i < 60; i++) {
        m += 1 / FPS;
        feed(srcs[i % 4], m, tier, OW, OH, engine);
        const fr = backend.fg.frames;
        if (fr.length >= 2) {
          for (const t of [0.25, 0.5, 0.75]) backend.present(fr[fr.length - 2].seq, fr[fr.length - 1].seq, t);
        }
        await backend.device.queue.onSubmittedWorkDone();
      }
      await sleep(300);
      timing.push({ tier: tname, flowMs: backend.flowMs, netMs: engine === 'neural' ? backend.fg.netMs : null, presentMs: backend.fg.presentMs, renderMs: backend.gpuMs });
    }
    results.timing = timing;
    html += `<h2>GPU time, 1920×1080 source → 3840×2160 output (${backend.f16 ? 'fp16' : 'fp32'} motion search)</h2>` +
      '<table><tr><th>Tier</th><th>Motion, per source frame</th><th>of which FlowNet</th><th>Per generated frame</th><th>Rest of the pipeline (upscale off)</th></tr>' +
      timing.map((r) => `<tr><td>${r.tier}</td><td>${r.flowMs?.toFixed(2) ?? '—'} ms</td><td>${r.netMs != null ? `${r.netMs.toFixed(2)} ms` : '—'}</td><td>${r.presentMs?.toFixed(2) ?? '—'} ms</td><td>${r.renderMs?.toFixed(2) ?? '—'} ms</td></tr>`).join('') +
      '</table>';
  }

  $out.innerHTML = html;
  window.__results = results;
  window.__done = true;
})().catch((e) => {
  document.getElementById('out').textContent = 'Error: ' + e.message;
  window.__error = e.message;
  console.error(e);
});
