(() => {
  const VU = globalThis.__VU;
  const $ = (id) => document.getElementById(id);
  const UP_HINTS = {
    auto: 'FSRCNNX network when the GPU has room; steps down to lighter methods when it doesn’t.',
    quality: 'FSRCNNX, a trained upscaling network, with colour from luma. Heaviest; best for live action.',
    anime: 'Anime4K, a network trained on anime and cartoons. Cleaner lines, flat colours stay flat.',
    fast: 'Edge-adaptive upscaling (AMD FSR 1 style). Light on the GPU.',
    performance: 'Sharpened bicubic. For older or integrated GPUs and battery saving.',
  };
  const FG_MULT_HINTS = {
    2: 'One generated frame between each pair of real ones.',
    3: 'Two generated frames between each pair of real ones.',
    4: 'Three generated frames between each pair of real ones.',
    display: 'A new frame on every screen refresh: the smoothest motion on any screen (60, 120, 144 Hz…).',
  };
  const FG_Q_HINTS = {
    auto: 'Starts at Quality and steps down when the GPU is busy.',
    quality: 'Finest motion search and sharpest warping.',
    balanced: 'Good motion edges at about half the cost.',
    performance: 'Lightest; for integrated GPUs and battery.',
  };
  const FG_E_HINTS = {
    neural: 'Neural motion: a small trained network (LiveGameEnhancer’s FlowNet) also proposes motion; the search still picks each block’s vector. Helps most on Balanced and Performance; costs about 2 ms more GPU time per video frame.',
    search: '',
  };
  const PCT = (v) => `${Math.round(v * 100)}%`;
  const FMT = {
    sharpness: PCT, hdrReach: PCT, hdrShaping: PCT, hdrWideColor: PCT, hdrColorLights: PCT, hdrStrength: PCT,
    hdrNeuralStrength: PCT,
    hdrColorBoost: (v) => `+${Math.round(v * 100)}%`,
    hdrPeak: (v) => `${(+v).toFixed(1)}× SDR white`,
  };
  const SLIDERS = Object.keys(FMT);
  const CHECKS = ['upscaleEnabled', 'hdrEnabled', 'fgEnabled', 'fgAudioSync', 'animeRestore', 'compare', 'stats'];
  const SELECTS = ['upscaleMode', 'hdrMode', 'hdrEngine', 'maxOutput', 'fgMultiplier', 'fgQuality', 'fgEngine'];

  let s = null;
  let host = null;
  let saveTimer = 0;
  let pending = {};

  const save = (patch) => {
    Object.assign(s, patch);
    Object.assign(pending, patch);
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => { VU.saveSettings(pending); pending = {}; }, 150);
  };

  function render() {
    $('enabled').checked = s.enabled;
    $('site').checked = !s.disabledSites.includes(host);
    $('site').disabled = !host;
    $('hostName').textContent = host || 'this page';
    for (const id of CHECKS) $(id).checked = !!s[id];
    for (const id of SELECTS) $(id).value = s[id];
    for (const id of SLIDERS) { $(id).value = s[id]; $(`${id}V`).textContent = FMT[id](s[id]); }

    $('upBody').classList.toggle('off', !s.upscaleEnabled);
    $('hdrBody').classList.toggle('off', !s.hdrEnabled);
    $('fgBody').classList.toggle('off', !s.fgEnabled);
    $('fgHint').textContent = [FG_MULT_HINTS[s.fgMultiplier], FG_Q_HINTS[s.fgQuality], FG_E_HINTS[s.fgEngine],
      'The picture is shown about one video frame late.'].filter(Boolean).join(' ');
    $('fgAudioHint').textContent = s.fgAudioSync
      ? 'Delays the sound to match through Web Audio, after you have clicked the page once. Stays routed that way until the page reloads.'
      : '';
    $('upHint').textContent = UP_HINTS[s.upscaleMode] || '';
    $('restoreRow').classList.toggle('hidden', s.upscaleMode !== 'anime');

    const hdrScreen = matchMedia('(dynamic-range: high)').matches;
    const usesHdr = s.hdrMode === 'hdr' || (s.hdrMode === 'auto' && hdrScreen);
    $('hdrOutRows').classList.toggle('hidden', !usesHdr);
    $('lookRow').classList.toggle('hidden', usesHdr);
    const neural = s.hdrEngine === 'neural';
    $('engineRow').classList.toggle('hidden', !usesHdr);
    $('neuralRow').classList.toggle('hidden', !neural);
    for (const el of document.querySelectorAll('.classic-only')) el.classList.toggle('hidden', neural);
    $('hdrHint').textContent = s.hdrMode === 'sdr' ? 'Local contrast and vibrance; works on any screen.'
      : hdrScreen ? (neural
        ? 'Neural: a small trained network decides how bright each part gets (LiveGameEnhancer’s model; needs WebGPU).'
        : 'HDR screen: highlights go brighter than normal white.')
      : s.hdrMode === 'hdr' ? 'No HDR screen detected: highlights will clip.'
      : 'No HDR screen detected: using the HDR look instead.';
    $('calibV').textContent = +s.displayPeak > 0 ? `${(+s.displayPeak).toFixed(1)}× SDR white` : 'not calibrated';
  }

  function bind() {
    $('enabled').addEventListener('change', (e) => save({ enabled: e.target.checked }));
    $('site').addEventListener('change', (e) => {
      const set = new Set(s.disabledSites);
      if (e.target.checked) set.delete(host); else set.add(host);
      save({ disabledSites: [...set] });
    });
    for (const id of CHECKS) {
      $(id).addEventListener('change', (e) => { save({ [id]: e.target.checked }); render(); });
    }
    for (const id of SELECTS) {
      $(id).addEventListener('change', (e) => { save({ [id]: e.target.value }); render(); });
    }
    for (const id of SLIDERS) {
      $(id).addEventListener('input', (e) => { save({ [id]: +e.target.value }); render(); });
    }
    // "More settings" stay open or closed per section between popup openings.
    for (const d of document.querySelectorAll('details.more')) {
      const key = `vu-more-${d.dataset.more}`;
      try { d.open = localStorage.getItem(key) === '1'; } catch {}
      d.addEventListener('toggle', () => { try { localStorage.setItem(key, d.open ? '1' : '0'); } catch {} });
    }
    $('calibrate').addEventListener('click', () => {
      chrome.tabs.create({ url: chrome.runtime.getURL('calibrate/calibrate.html') });
    });
  }

  const esc = (x) => String(x).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

  // Status card: a header (state + GPU backend), then for an active video
  // three figures (output size, frame rate, GPU time) and one line per feature.
  function head(kind, title, chip) {
    return `<div class="st-head"><span class="dot ${kind}"></span><b>${title}</b>` +
      (chip ? `<span class="chip">${esc(chip)}</span>` : '') + '</div>';
  }
  const tile = (k, v, sub) => `<div class="tile"><span class="k">${k}</span><span class="v">${esc(v)}</span>` +
    `<span class="s">${sub ? esc(sub) : '&nbsp;'}</span></div>`;
  const feat = (name, value, on) => `<div><dt>${name}</dt><dd class="${on ? '' : 'off'}">${esc(on ? value : 'Off')}</dd></div>`;

  function active(st) {
    const fg = st.fgInfo;
    const chip = `${st.backend || ''}${st.fp16 ? ' · fp16' : ''}`;
    const upscaled = st.out && st.out !== st.src;
    const tiles = [
      tile('Output', st.out || st.src, upscaled ? `from ${st.src}` : 'native size'),
      fg && fg.out ? tile('FPS', `${fg.out}`, `from ${st.fps}`) : tile('FPS', `${st.fps || '—'}`, 'source'),
      tile('GPU', st.gpuMs != null ? `${st.gpuMs.toFixed(1)} ms` : '—', 'per frame'),
    ];
    // "HDR · Neural · peak 4× · display 2.0×" -> "Neural · peak 4× · display 2.0×"
    const tone = (st.tone || '').replace(/^HDR · /, '');
    let fgText = '';
    if (fg) fgText = fg.note ? fg.note : `${fg.mode} · ${fg.tier}${fg.auto ? ' (auto)' : ''}${fg.motion ? ` · ${fg.motion}` : ''}`;
    return head('ok', 'Active', chip) +
      `<div class="tiles">${tiles.join('')}</div>` +
      '<dl class="feats">' +
      feat('Upscale', `${st.tier || '—'}${st.upAuto ? ' (auto)' : ''}`, st.upscaleOn) +
      feat('HDR', tone, st.hdrOn) +
      feat('Frame gen', fgText, !!fg) +
      '</dl>';
  }

  function showStatus(st) {
    const el = $('status');
    const note = (kind, title, text) => head(kind, title) + (text ? `<p>${text}</p>` : '');
    if (!st || st.state === 'none') {
      el.innerHTML = note('idle', 'No video yet', 'Start playing a video on this page.');
      return;
    }
    const msg = {
      active: () => active(st),
      idle: () => note('idle', 'Video found', 'It starts once it plays and is at least 320 px wide.'),
      disabled: () => note('idle', 'Off for this site'),
      'nothing-on': () => note('idle', 'Nothing to do', 'Upscale, HDR and frame generation are all off.'),
      drm: () => note('warn', 'DRM-protected video', 'The browser doesn’t let extensions read its frames.'),
      recovering: () => note('warn', `Waiting for the GPU (attempt ${st.attempt || 1})`, 'Retrying automatically; the normal picture shows meanwhile.'),
      'cross-origin': () => note('warn', 'Video from another site', 'It doesn’t allow reading its frames (often an ad). Resumes with the next video.'),
      failed: () => note('warn', 'Couldn’t process this video'),
    }[st.state];
    el.innerHTML = msg ? msg() : note('idle', esc(st.state));
    if (st.error && st.state !== 'active') {
      const d = document.createElement('div');
      d.className = 'err';
      d.textContent = st.error;
      el.append(d);
    }
  }

  async function main() {
    s = await VU.loadSettings();
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    try {
      const u = new URL(tab?.url || '');
      if (u.protocol === 'http:' || u.protocol === 'https:') host = u.hostname;
    } catch {}
    render();
    bind();
    VU.onSettingsChanged((n) => { s = n; render(); });
    const poll = () => {
      if (!tab?.id) return showStatus(null);
      chrome.tabs.sendMessage(tab.id, { type: 'vu-status' }, (st) => {
        void chrome.runtime.lastError;
        showStatus(st);
      });
    };
    poll();
    setInterval(poll, 1000);
  }

  main();
})();
