// Shared settings: defaults, load/save, change notifications.
// Uses chrome.storage.sync inside the extension; falls back to an in-memory
// store (with VU.overrides) when loaded by the standalone test harness.
(() => {
  const VU = (globalThis.__VU ||= {});
  if (VU.DEFAULTS) return;

  VU.DEFAULTS = Object.freeze({
    enabled: true,
    disabledSites: [],
    // Upscale
    upscaleEnabled: true,
    upscaleMode: 'auto',   // auto | performance | fast | quality | anime
    animeRestore: false,   // Anime mode: Anime4K Restore first (blurry/compressed sources)
    sharpness: 0.5,        // 0..1
    maxOutput: '2160',     // 1440 | 2160 | native
    // HDR (independent of upscaling)
    hdrEnabled: false,
    hdrMode: 'auto',       // auto | hdr | sdr (HDR look on any screen)
    hdrEngine: 'neural',   // neural (LiveGameEnhancer's network; true HDR on WebGPU) | classic (analytic)
    hdrNeuralStrength: 1,  // neural: 0 = the SDR picture .. 1 = the network's
    hdrPeak: 4.0,          // brightest highlights, x SDR white (1.5..12)
    hdrReach: 0.5,         // how far down the tonal range expansion reaches
    hdrShaping: 0.5,       // dim rim / bright centre for blown-out areas
    hdrColorBoost: 0.15,   // extra chroma (Oklab), skin excluded
    hdrWideColor: 0.5,     // vivid colours toward the P3 edge
    hdrColorLights: 0.5,   // coloured lights brighten like white ones
    hdrStrength: 0.5,      // HDR look strength (SDR screens)
    displayPeak: 0,        // calibrated display maximum, x SDR white (0 = not calibrated)
    // Frame generation (independent of the other two; WebGPU only)
    fgEnabled: false,
    fgMultiplier: 'display', // '2' | '3' | '4' | 'display' (a new frame every refresh)
    fgQuality: 'auto',     // auto | quality | balanced | performance
    fgEngine: 'search',    // motion: search (block matching) | neural (plus LiveGameEnhancer's FlowNet)
    fgAudioSync: false,    // delay the sound to match (Web Audio)
    // Shared
    compare: false,
    stats: false,
  });

  // v0.1 keys -> current ones.
  const TIER_TO_MODE = { auto: 'auto', performance: 'performance', balanced: 'fast', quality: 'quality', anime: 'anime' };
  function migrate(s) {
    const patch = {};
    if (s.tier !== undefined) {
      patch.upscaleMode = TIER_TO_MODE[s.tier] || 'auto';
    }
    if (s.hdrMode === 'off') { patch.hdrEnabled = false; patch.hdrMode = 'auto'; }
    return patch;
  }

  const hasStorage = typeof chrome !== 'undefined' && !!(chrome.storage && chrome.storage.sync);
  let local = null;
  const listeners = new Set();

  VU.loadSettings = async () => {
    if (!hasStorage) {
      local ||= { ...VU.DEFAULTS, ...(VU.overrides || {}) };
      return { ...local };
    }
    const raw = await chrome.storage.sync.get(null);
    const patch = migrate(raw);
    if (Object.keys(patch).length) {
      await chrome.storage.sync.set(patch);
      if (raw.tier !== undefined) await chrome.storage.sync.remove('tier');
    }
    const s = { ...VU.DEFAULTS, ...raw, ...patch };
    delete s.tier;
    return s;
  };

  VU.saveSettings = async (patch) => {
    if (hasStorage) return chrome.storage.sync.set(patch);
    local = { ...(local || { ...VU.DEFAULTS, ...(VU.overrides || {}) }), ...patch };
    listeners.forEach((fn) => fn({ ...local }));
  };

  VU.onSettingsChanged = (fn) => {
    if (hasStorage) {
      chrome.storage.onChanged.addListener((_changes, area) => {
        if (area === 'sync') VU.loadSettings().then(fn);
      });
    } else {
      listeners.add(fn);
    }
  };
})();
