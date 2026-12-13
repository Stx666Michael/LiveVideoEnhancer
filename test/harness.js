// Standalone test page: runs the same content-script code without the
// extension, on a generated test video (canvas -> captureStream -> <video>).
// URL params: backend=webgl2, up=..., hdr=..., compare=0, w=, h=, src=<video url>,
// fg=2|3|4|display (frame generation), fgq=auto|quality|balanced|performance,
// fps=24 (generated video's frame rate)
(() => {
  const VU = globalThis.__VU;
  const q = new URLSearchParams(location.search);
  VU.forceBackend = q.get('backend') || undefined;
  VU.assetBase = '../';
  VU.overrides = {
    upscaleEnabled: q.get('up') !== 'off',
    upscaleMode: q.get('up') && q.get('up') !== 'off' ? q.get('up') : 'quality',
    hdrEnabled: !!q.get('hdr') && q.get('hdr') !== 'off',
    hdrMode: q.get('hdr') && q.get('hdr') !== 'off' ? q.get('hdr') : 'auto',
    ...(q.get('engine') ? { hdrEngine: q.get('engine') } : {}),
    compare: q.get('compare') !== '0',
    stats: true,
    fgEnabled: !!q.get('fg') && q.get('fg') !== 'off',
    fgMultiplier: q.get('fg') && q.get('fg') !== 'off' ? q.get('fg') : 'display',
    fgQuality: q.get('fgq') || 'auto',
    ...(q.get('motion') ? { fgEngine: q.get('motion') } : {}),
  };
  const FPS = +(q.get('fps') || 30);

  const video = document.getElementById('v');
  const W = +(q.get('w') || 960), H = +(q.get('h') || 540);

  if (q.get('src')) {
    video.crossOrigin = 'anonymous';
    video.src = q.get('src');
  } else {
    const cv = document.createElement('canvas');
    cv.width = W; cv.height = H;
    const g = cv.getContext('2d');

    // Fixed "photo-like" texture: smoothed noise.
    const tex = document.createElement('canvas');
    tex.width = 240; tex.height = 160;
    const tg = tex.getContext('2d');
    const img = tg.createImageData(240, 160);
    let seed = 1;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = 90 + rnd() * 120;
      img.data[i] = v * 0.9; img.data[i + 1] = v * 0.75; img.data[i + 2] = v * 0.6; img.data[i + 3] = 255;
    }
    tg.putImageData(img, 0, 0);
    tg.filter = 'blur(1px)';
    tg.drawImage(tex, 0, 0);

    const draw = (t) => {
      g.fillStyle = '#26303a';
      g.fillRect(0, 0, W, H);

      // Dark smooth gradient (8-bit banding test) + bright gradient.
      const gr = g.createLinearGradient(0, 0, W, 0);
      gr.addColorStop(0, '#0b0d10'); gr.addColorStop(1, '#2a3038');
      g.fillStyle = gr; g.fillRect(0, 0, W, 60);
      const gr2 = g.createLinearGradient(0, 0, W, 0);
      gr2.addColorStop(0, '#000'); gr2.addColorStop(0.5, '#888'); gr2.addColorStop(1, '#fff');
      g.fillStyle = gr2; g.fillRect(0, 60, W, 30);

      // Text at several small sizes.
      g.fillStyle = '#fff';
      let y = 116;
      for (const px of [9, 11, 13, 16, 20]) {
        g.font = `${px}px sans-serif`;
        g.fillText(`The quick brown fox jumps over the lazy dog 0123456789 (${px}px)`, 12, y);
        y += px + 8;
      }

      // Siemens star (fine radial lines, aliasing / edge test).
      const cx = W * 0.8, cy = H * 0.36, R = 90;
      g.save(); g.translate(cx, cy); g.rotate(t * 0.15);
      for (let i = 0; i < 36; i++) {
        g.beginPath(); g.moveTo(0, 0);
        g.arc(0, 0, R, (i * 2 * Math.PI) / 36, ((i + 0.5) * 2 * Math.PI) / 36);
        g.closePath(); g.fillStyle = i % 2 ? '#111' : '#eee'; g.fill();
      }
      g.restore();

      // Anime-style flat shapes with dark outlines, moving.
      const ax = ((t * 50) % (W + 300)) - 150;
      g.lineWidth = 2; g.strokeStyle = '#1a1a1a';
      g.fillStyle = '#f2b6a0'; g.beginPath(); g.arc(ax, 360, 60, 0, Math.PI * 2); g.fill(); g.stroke();
      g.fillStyle = '#5a7bd8'; g.beginPath(); g.ellipse(ax + 110, 400, 45, 70, 0.4, 0, Math.PI * 2); g.fill(); g.stroke();
      g.fillStyle = '#ffe36b'; g.beginPath(); g.moveTo(ax - 120, 450); g.lineTo(ax - 60, 330); g.lineTo(ax - 10, 460); g.closePath(); g.fill(); g.stroke();
      g.fillStyle = '#fff'; g.beginPath(); g.arc(ax - 18, 345, 9, 0, Math.PI * 2); g.fill();

      // Photo-like texture and a bright highlight (HDR expansion test).
      g.drawImage(tex, W - 260, H - 180);
      const hl = g.createRadialGradient(W - 140, H - 100, 2, W - 140, H - 100, 50);
      hl.addColorStop(0, 'rgba(255,255,240,1)'); hl.addColorStop(1, 'rgba(255,255,240,0)');
      g.fillStyle = hl; g.fillRect(W - 200, H - 160, 120, 120);

      // Fine grid / diagonal lines.
      g.strokeStyle = '#ccc'; g.lineWidth = 1;
      for (let i = 0; i < 12; i++) {
        g.beginPath(); g.moveTo(12 + i * 6, H - 20); g.lineTo(60 + i * 6, H - 120); g.stroke();
      }
      // Panning texture strip (frame generation: smooth motion test) and a
      // static subtitle over it (must stay crisp, no halo).
      const px = ((t * 240) % 240);
      for (let k = -1; k < Math.ceil(W / 240) + 1; k++) g.drawImage(tex, k * 240 - px, H - 360, 240, 160);
      g.font = 'bold 22px sans-serif'; g.lineWidth = 4; g.strokeStyle = '#000'; g.fillStyle = '#fff';
      g.strokeText('Subtitles stay still while the picture moves', 40, H - 230);
      g.fillText('Subtitles stay still while the picture moves', 40, H - 230);

      g.font = '12px monospace'; g.fillStyle = '#9f9';
      g.fillText(`t=${t.toFixed(2)}`, W - 90, H - 8);
    };

    video.srcObject = cv.captureStream(FPS);
    const t0 = performance.now();
    draw(0);
    setInterval(() => draw((performance.now() - t0) / 1000), 1000 / FPS);
  }
  video.play().catch(() => {});

  // Controls.
  VU.loadSettings().then((s) => {
    for (const id of ['upscaleMode', 'hdrMode', 'fgMultiplier', 'fgQuality']) {
      const el = document.getElementById(id);
      el.value = s[id];
      el.addEventListener('change', () => VU.saveSettings({ [id]: el.value }));
    }
    for (const id of ['sharpness', 'hdrPeak']) {
      const el = document.getElementById(id);
      el.value = s[id];
      el.addEventListener('input', () => VU.saveSettings({ [id]: +el.value }));
    }
    for (const id of ['upscaleEnabled', 'hdrEnabled', 'fgEnabled', 'compare', 'stats']) {
      const el = document.getElementById(id);
      el.checked = s[id];
      el.addEventListener('change', () => VU.saveSettings({ [id]: el.checked }));
    }
  });

  setInterval(() => {
    document.getElementById('st').textContent = JSON.stringify(VU.status?.() || {});
  }, 1000);
})();
