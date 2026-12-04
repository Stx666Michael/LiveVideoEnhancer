// Shared settings: defaults, load/save, change notifications.
// Uses chrome.storage.sync inside the extension; falls back to an in-memory
// store (with VU.overrides) when loaded by the standalone test harness.
(() => {
  const VU = (globalThis.__VU ||= {});
  if (VU.DEFAULTS) return;

  VU.DEFAULTS = Object.freeze({
    enabled: true,
    disabledSites: [],
    tier: 'auto',        // auto | performance | balanced | quality | anime
    sharpness: 0.6,      // 0..1
    hdrMode: 'off',      // off | auto | hdr | sdr
    hdrPeak: 3.0,        // HDR peak, multiples of SDR white (1.5..5)
    hdrStrength: 0.5,    // local tone / vibrance strength 0..1
    maxOutput: '2160',   // 1440 | 2160 | native
    compare: false,      // before/after split
    stats: false,        // stats HUD
  });

  const hasStorage = typeof chrome !== 'undefined' && !!(chrome.storage && chrome.storage.sync);
  let local = null;
  const listeners = new Set();

  VU.loadSettings = async () => {
    if (!hasStorage) {
      local ||= { ...VU.DEFAULTS, ...(VU.overrides || {}) };
      return { ...local };
    }
    const s = await chrome.storage.sync.get({ ...VU.DEFAULTS });
    return { ...VU.DEFAULTS, ...s };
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
