(() => {
  const VU = globalThis.__VU;
  const $ = (id) => document.getElementById(id);
  const TIER_HINTS = {
    auto: 'Starts at Balanced and moves between Performance and Quality based on GPU load.',
    performance: 'Sharpened bicubic, one pass. For older or integrated GPUs and battery saving.',
    balanced: 'Edge-adaptive upscaling (FSR 1-style) + adaptive sharpening.',
    quality: 'Adds compression-artifact cleanup, debanding and full-color edge reconstruction.',
    anime: 'Tuned for line art: cleaner flat colors, crisper and darker lines.',
  };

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
    for (const id of ['tier', 'hdrMode', 'maxOutput']) $(id).value = s[id];
    for (const id of ['sharpness', 'hdrPeak', 'hdrStrength']) {
      $(id).value = s[id];
      $(`${id}V`).textContent = id === 'hdrPeak' ? `${(+s[id]).toFixed(1)}× SDR white` : `${Math.round(s[id] * 100)}%`;
    }
    $('compare').checked = s.compare;
    $('stats').checked = s.stats;
    $('tierHint').textContent = TIER_HINTS[s.tier] || '';

    const hdrScreen = matchMedia('(dynamic-range: high)').matches;
    const usesHdr = s.hdrMode === 'hdr' || (s.hdrMode === 'auto' && hdrScreen);
    $('peakRow').classList.toggle('hidden', !usesHdr);
    $('strengthRow').classList.toggle('hidden', s.hdrMode === 'off');
    $('hdrHint').textContent = s.hdrMode === 'off' ? ''
      : hdrScreen ? 'HDR screen detected: Auto expands highlights above SDR white.'
      : 'No HDR screen detected: Auto uses the HDR look (local contrast + vibrance).';
  }

  function bind() {
    $('enabled').addEventListener('change', (e) => save({ enabled: e.target.checked }));
    $('site').addEventListener('change', (e) => {
      const set = new Set(s.disabledSites);
      if (e.target.checked) set.delete(host); else set.add(host);
      save({ disabledSites: [...set] });
    });
    for (const id of ['tier', 'hdrMode', 'maxOutput']) {
      $(id).addEventListener('change', (e) => { save({ [id]: e.target.value }); render(); });
    }
    for (const id of ['sharpness', 'hdrPeak', 'hdrStrength']) {
      $(id).addEventListener('input', (e) => { save({ [id]: +e.target.value }); render(); });
    }
    for (const id of ['compare', 'stats']) {
      $(id).addEventListener('change', (e) => save({ [id]: e.target.checked }));
    }
  }

  function showStatus(st) {
    const el = $('status');
    el.className = 'status';
    if (!st || st.state === 'none') {
      el.textContent = 'No video found on this page yet. Start playing one.';
      return;
    }
    const msg = {
      active: () => {
        el.classList.add('ok');
        const parts = [`<b>Active</b> · ${st.backend}${st.fp16 ? ' (fp16)' : ''} · ${st.tier}`];
        if (st.out) parts.push(`${st.src} → ${st.out}`);
        if (st.tone) parts.push(st.tone + (st.gpuMs != null ? ` · GPU ${st.gpuMs.toFixed(2)} ms` : ''));
        return parts.join('<br>');
      },
      idle: () => 'Video found. It starts once it plays and is at least 320 px wide.',
      disabled: () => 'Turned off for this site.',
      drm: () => { el.classList.add('warn'); return '<b>DRM-protected video.</b> The browser does not let extensions read its frames, so it can’t be upscaled.'; },
      recovering: () => {
        el.classList.add('warn');
        return `<b>Waiting for the GPU</b> (attempt ${st.attempt || 1}). Retrying automatically; the normal picture shows meanwhile.`;
      },
      'cross-origin': () => {
        el.classList.add('warn');
        return '<b>This video comes from another site</b> that doesn’t allow reading its frames (often an ad). Upscaling resumes with the next video.';
      },
      failed: () => { el.classList.add('warn'); return '<b>Couldn’t process this video.</b>'; },
    }[st.state];
    el.innerHTML = msg ? msg() : escapeHtml(st.state);
    if (st.error && st.state !== 'active') {
      const d = document.createElement('div');
      d.className = 'err';
      d.textContent = st.error;
      el.append(d);
    }
  }

  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

  async function main() {
    s = await VU.loadSettings();
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    try {
      const u = new URL(tab?.url || '');
      if (u.protocol === 'http:' || u.protocol === 'https:') host = u.hostname;
    } catch {}
    render();
    bind();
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
