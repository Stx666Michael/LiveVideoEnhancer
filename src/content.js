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
  // video -> { reason: 'drm' | 'cross-origin' | 'failed', src, until, error }
  // Tied to the video's current source: sites like YouTube and bilibili reuse
  // one <video> element for ads and every following video.
  const bad = new WeakMap();

  // For iframes (embedded players) the per-site switch follows the top page.
  const host = (() => {
    try {
      const ao = location.ancestorOrigins;
      if (ao && ao.length) return new URL(ao[ao.length - 1]).hostname;
    } catch {}
    return location.hostname;
  })();

  const enabledHere = () => settings.enabled && !(settings.disabledSites || []).includes(host);

  const streamIds = new WeakMap();
  let streamSeq = 0;
  function srcKey(v) {
    if (v.srcObject) {
      if (!streamIds.has(v.srcObject)) streamIds.set(v.srcObject, ++streamSeq);
      return `stream:${streamIds.get(v.srcObject)}`;
    }
    return v.currentSrc || v.src || '';
  }

  function markBad(v, reason, error, ms = Infinity) {
    bad.set(v, { reason, src: srcKey(v), until: performance.now() + ms, error });
  }

  function badReason(v) {
    if (v.mediaKeys) return 'drm';
    const b = bad.get(v);
    if (!b) return null;
    if (b.src !== srcKey(v) || performance.now() > b.until) { bad.delete(v); return null; }
    return b.reason;
  }

  function eligible(v) {
    if (badReason(v)) return false;
    if (v.readyState < 2 || !v.videoWidth) return false;
    const r = v.getBoundingClientRect();
    return r.width >= 320 && r.height >= 160;
  }

  // The current video keeps its enhancer through brief interruptions (ads,
  // quality switches, next video loading) instead of being torn down and
  // rebuilt: rebuilding repeatedly is what gets a page's GPU access blocked.
  function keep(v) {
    if (!v.isConnected || badReason(v)) return false;
    const r = v.getBoundingClientRect();
    return r.width >= 160 && r.height >= 90;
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
    if (!settings.upscaleEnabled && !settings.hdrEnabled && !settings.fgEnabled) {
      // All switches off: leave the site's own picture alone.
      stop();
      state = vids.length ? 'nothing-on' : 'none';
      return;
    }
    let best = null, bestScore = 0;
    for (const v of vids) {
      if (!eligible(v)) continue;
      const r = v.getBoundingClientRect();
      const score = r.width * r.height * (v.paused ? 0.5 : 1);
      if (score > bestScore) { best = v; bestScore = score; }
    }
    if (enh && best !== enh.video && keep(enh.video)) {
      // Only switch to another video if it is clearly the main one now.
      const r = enh.video.getBoundingClientRect();
      const cur = r.width * r.height * (enh.video.paused ? 0.5 : 1);
      if (!best || bestScore < cur * 2) best = enh.video;
    }
    if (best !== enh?.video) {
      stop();
      if (best) start(best);
    }
    if (enh) {
      state = enh.state;
      return;
    }
    state = vids.length ? 'idle' : 'none';
    for (const v of vids) {
      const reason = badReason(v);
      if (reason === 'drm') { state = 'drm'; break; }
      if (reason) state = reason;
    }
  }

  const schedule = (ms = 250) => { if (!timer) timer = setTimeout(pick, ms); };

  function start(v) {
    enh = new VU.Enhancer(v, () => settings, (video, reason, err) => {
      markBad(video, reason, err?.message);
      if (enh?.video === video) stop();
      schedule(0);
    });
    enh.init();
  }

  function stop() {
    enh?.destroy();
    enh = null;
  }

  function status() {
    if (enh) {
      const s = enh.status();
      return { ...s, host, state: s.state };
    }
    let error = null;
    for (const v of document.querySelectorAll('video')) error ||= bad.get(v)?.error || null;
    return { state, host, error };
  }
  VU.status = status;
  VU.debug = { enhancer: () => enh };

  for (const t of ['play', 'playing', 'pause', 'loadeddata', 'resize']) {
    document.addEventListener(t, () => schedule(), true);
  }
  // New source in the same element: forget failures from the previous source.
  for (const t of ['loadstart', 'emptied']) {
    document.addEventListener(t, (e) => {
      if (e.target instanceof HTMLVideoElement && bad.get(e.target)?.reason !== 'drm') bad.delete(e.target);
      schedule();
    }, true);
  }
  // Seeking: frame generation's history is from the old position.
  document.addEventListener('seeking', (e) => { if (enh && e.target === enh.video) enh.onSeek(); }, true);
  document.addEventListener('encrypted', (e) => {
    if (e.target instanceof HTMLVideoElement) { markBad(e.target, 'drm'); schedule(0); }
  }, true);
  document.addEventListener('fullscreenchange', () => { schedule(100); enh?.draw(); });
  window.addEventListener('resize', () => { schedule(); enh?.draw(); });
  matchMedia('(dynamic-range: high)').addEventListener('change', () => enh?.refresh());
  new MutationObserver(() => schedule(500)).observe(document.documentElement, { childList: true, subtree: true });

  if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
      if (msg?.type !== 'vu-status') return;
      if (enh || ['disabled', 'nothing-on', 'drm', 'cross-origin', 'failed'].includes(state)) {
        reply(status());
        return;
      }
      // Let a frame that actually has a video answer first.
      if (window === window.top) { setTimeout(() => reply(status()), 150); return true; }
    });
  }

  VU.loadSettings().then((s) => { settings = s; schedule(0); });
  VU.onSettingsChanged((s) => { settings = s; schedule(0); enh?.refresh(); });
})();
