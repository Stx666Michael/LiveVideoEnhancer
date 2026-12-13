// FlowNet checks (see flownet.html):
//  1. parity with LiveGameEnhancer's PyTorch FlowNet on the fixture pair:
//     the 512x288 input, flow both ways, occlusion logits;
//  2. GPU time of one run (encoder of the new frame + decoder of the pair).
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

  try {
    const adapter = await navigator.gpu.requestAdapter();
    const dev = await adapter.requestDevice({
      requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    });
    dev.addEventListener('uncapturederror', (e) => console.error('[test] WebGPU error:', e.error.message));
    if (q.get('block')) { const [px, ob, ks] = q.get('block').split(',').map(Number); VU.flownetBlock = () => ({ px, ob, ks }); }
    const runner = new VU.FlowNetRunner(dev, { timestamps: dev.features.has('timestamp-query'), profile: q.has('profile') });
    await runner.whenReady();
    const net = await VU.flowNet(dev);
    const { IW, IH, OW, OH } = VU.FLOWNET.SPEC;
    const base = 'fixtures/flownet/';
    const meta = await (await fetch(base + 'fixture.json')).json();

    async function pngPixels(url) {
      const bmp = await createImageBitmap(await (await fetch(url)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const c = new OffscreenCanvas(bmp.width, bmp.height);
      const g = c.getContext('2d');
      g.drawImage(bmp, 0, 0);
      return { w: bmp.width, h: bmp.height, data: g.getImageData(0, 0, bmp.width, bmp.height).data };
    }
    function rgbaTexture({ w, h, data }) {
      const t = dev.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      dev.queue.writeTexture({ texture: t }, data, { bytesPerRow: w * 4 }, [w, h]);
      return t;
    }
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
    // rgba16float texture -> Float32Array (w*h*4).
    async function readTex(tex) {
      const w = tex.width, h = tex.height, bpr = Math.ceil((w * 8) / 256) * 256;
      const rb = dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = dev.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [w, h]);
      dev.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const u16 = new Uint16Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy();
      const f = new Float32Array(w * h * 4);
      const half = (v) => {
        const s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 31, m = v & 1023;
        return e === 0 ? s * m * 2 ** -24 : e === 31 ? NaN : s * (1 + m / 1024) * 2 ** (e - 15);
      };
      for (let y = 0; y < h; y++) for (let x = 0; x < w * 4; x++) f[y * w * 4 + x] = half(u16[(y * bpr) / 2 + x]);
      return f;
    }

    const [A, B, TA] = await Promise.all([pngPixels(base + meta.frames[0]), pngPixels(base + meta.frames[1]), pngPixels(base + meta.thumbs[0])]);
    const texA = rgbaTexture(A), texB = rgbaTexture(B);

    // 1a. The 512x288 input of frame A.
    {
      const enc = dev.createCommandEncoder();
      runner.encode(enc, texA, 0);
      dev.queue.submit([enc.finish()]);
      const got = await readBuf(net.t.input, 3 * IW * IH);
      let worst = 0, off = 0;
      for (let c = 0; c < 3; c++) for (let i = 0; i < IW * IH; i++) {
        const d = Math.abs((got[c * IW * IH + i] + 0.5) * 255 - TA.data[i * 4 + c]);
        worst = Math.max(worst, d);
        if (d > 0.5) off++;
      }
      check('512×288 input (frame A, 8-bit levels)', `max ${worst.toFixed(2)}, ${off} values off`, worst <= 1.01 && off < 50, '≤ 1 level, rounding ties only');
    }

    // 1b. The network on the pair (A in slot 0, B in slot 1).
    const enc = dev.createCommandEncoder();
    const ran = runner.encode(enc, texB, 1, 0);
    dev.queue.submit([enc.finish()]);
    const flow = await readTex(runner.flow), occ = await readTex(runner.occ);
    const ref = new Float32Array(await (await fetch(base + meta.out)).arrayBuffer());
    const P = OW * OH;
    const stats = (chs, tex) => {
      const d = [];
      for (const [c, tc] of chs) for (let i = 0; i < P; i++) d.push(Math.abs(tex[i * 4 + tc] - ref[c * P + i]));
      d.sort((a, b) => a - b);
      return { mean: d.reduce((a, b) => a + b, 0) / d.length, p99: d[Math.floor(d.length * 0.99)], max: d.at(-1) };
    };
    const fmt = (s) => `mean ${s.mean.toFixed(4)}, p99 ${s.p99.toFixed(4)}, max ${s.max.toFixed(3)}`;
    check('decoder ran', ran ? 'yes' : 'no', ran, 'yes');
    const sf = stats([[0, 0], [1, 1]], flow), sb = stats([[2, 2], [3, 3]], flow), so = stats([[4, 0], [5, 1]], occ);
    check('flow A→B vs PyTorch (512-px units)', fmt(sf), sf.mean < 0.02 && sf.p99 < 0.1, 'mean < 0.02, p99 < 0.1');
    check('flow B→A vs PyTorch (512-px units)', fmt(sb), sb.mean < 0.02 && sb.p99 < 0.1, 'mean < 0.02, p99 < 0.1');
    check('occlusion logits vs PyTorch', fmt(so), so.mean < 0.02 && so.p99 < 0.1, 'mean < 0.02, p99 < 0.1');
    // What the network sees: the disc's and the background's motion.
    const at = (x, y) => { const i = (Math.floor(y / 4) * OW + Math.floor(x / 4)) * 4; return [flow[i], flow[i + 1]]; };
    const [dx, dy] = meta.disc_A, d = at(dx, dy), bg = at(400, 80);
    check('disc motion A→B (x)', `${d[0].toFixed(1)} px (true ${meta.disc_motion[0].toFixed(1)})`, null, 'reported');
    check('camera motion A→B (x)', `${bg[0].toFixed(1)} px (true ${meta.camera_motion[0].toFixed(1)})`, null, 'reported');
    show();

    // 2. GPU time per run (encoder of one new frame + decoder of the pair).
    if (!q.has('notime') && runner.qs) {
      for (let i = 0; i < 40; i++) {
        const e = dev.createCommandEncoder();
        runner.encode(e, i % 2 ? texA : texB, i % 3, (i + 2) % 3);
        dev.queue.submit([e.finish()]);
        runner.collect();
        await dev.queue.onSubmittedWorkDone();
      }
      await new Promise((r) => setTimeout(r, 100));
      check('GPU time per frame pair', `${runner.ms.toFixed(2)} ms${runner.prof ? ' (sum of steps, each its own pass)' : ''}`, runner.ms < 4, '< 4 ms');
      let extra = '';
      if (runner.prof) {
        extra = '<table><tr><th>Step</th><th>GPU ms</th></tr>' + Object.entries(runner.prof)
          .map(([k, v]) => `<tr><td>${k}</td><td>${v.toFixed(3)}</td></tr>`).join('') + '</table>';
      }
      show(extra);
    }
    window.__done = rows;
  } catch (e) {
    console.error(e);
    document.getElementById('out').textContent = `Error: ${e.message}`;
    window.__done = { error: e.message };
  }
})();
