// Content script entry: finds the main video on the page (largest visible,
// playing, non-DRM), attaches one Enhancer to it, and answers popup status
// requests.
(() => {
  const VU = (globalThis.__VU ||= {});
  if (VU.started) return;
  VU.started = true;

  let settings = null;
  let enh = null;
  let state = 'none';
  let timer = 0;
  const bad = new WeakMap(); // video -> 'drm' | 'cross-origin' | 'unsupported'

  // For iframes (embedded players) the per-site switch follows the top page.
  const host = (() => {
    try {
      const ao = location.ancestorOrigins;
      if (ao && ao.length) return new URL(ao[ao.length - 1]).hostname;
    } catch {}
    return location.hostname;
  })();

  const enabledHere = () => settings.enabled && !(settings.disabledSites || []).includes(host);

  function eligible(v) {
    if (bad.has(v)) return false;
    if (v.mediaKeys) { bad.set(v, 'drm'); return false; }
    if (v.readyState < 2 || !v.videoWidth) return false;
    const r = v.getBoundingClientRect();
    return r.width >= 320 && r.height >= 160;
  }

  function pick() {
    timer = 0;
    if (!settings) return;
    const vids = document.querySelectorAll('video');
    if (!enabledHere()) {
      stop();
      state = vids.length ? 'disabled' : 'none';
      return;
    }
    let best = null, bestScore = 0;
    for (const v of vids) {
      if (!eligible(v)) continue;
      const r = v.getBoundingClientRect();
      const score = r.width * r.height * (v.paused ? 0.5 : 1);
      if (score > bestScore) { best = v; bestScore = score; }
    }
    if (best !== enh?.video) {
      stop();
      if (best) start(best);
    }
    if (enh) state = 'active';
    else if ([...vids].some((v) => bad.get(v) === 'drm')) state = 'drm';
    else if ([...vids].some((v) => bad.has(v))) state = 'unsupported';
    else state = vids.length ? 'idle' : 'none';
  }

  const schedule = (ms = 250) => { if (!timer) timer = setTimeout(pick, ms); };

  function start(v) {
    const e = new VU.Enhancer(v, () => settings, (video, reason) => {
      bad.set(video, reason);
      if (enh?.video === video) stop();
      schedule(0);
    });
    enh = e;
    e.init().catch((err) => {
      console.warn('[VU] could not start:', err);
      bad.set(v, 'unsupported');
      if (enh === e) stop();
      schedule(0);
    });
  }

  function stop() {
    enh?.destroy();
    enh = null;
  }

  function status() {
    return { state, host, ...(enh && state === 'active' ? enh.status() : {}) };
  }
  VU.status = status;

  for (const t of ['play', 'playing', 'pause', 'loadeddata', 'resize', 'emptied']) {
    document.addEventListener(t, () => schedule(), true);
  }
  document.addEventListener('encrypted', (e) => {
    if (e.target instanceof HTMLVideoElement) { bad.set(e.target, 'drm'); schedule(0); }
  }, true);
  document.addEventListener('fullscreenchange', () => { schedule(100); enh?.draw(); });
  window.addEventListener('resize', () => { schedule(); enh?.draw(); });
  matchMedia('(dynamic-range: high)').addEventListener('change', () => enh?.refresh());
  new MutationObserver(() => schedule(500)).observe(document.documentElement, { childList: true, subtree: true });

  if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
      if (msg?.type !== 'vu-status') return;
      const s = status();
      if (s.state !== 'none' && s.state !== 'idle') { reply(s); return; }
      // Let a frame that actually has a video answer first.
      if (window === window.top) { setTimeout(() => reply(status()), 150); return true; }
    });
  }

  VU.loadSettings().then((s) => { settings = s; schedule(0); });
  VU.onSettingsChanged((s) => { settings = s; schedule(0); enh?.refresh(); });
})();
