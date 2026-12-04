// One Enhancer drives one <video>: picks a GPU backend, renders once per new
// video frame (requestVideoFrameCallback), adapts the Auto tier to measured
// cost, and shows the optional stats HUD.
(() => {
  const VU = (globalThis.__VU ||= {});
  const TIER_IDS = { performance: 0, balanced: 1, quality: 2, anime: 3 };
  const TIER_NAMES = ['Performance', 'Balanced', 'Quality', 'Anime'];
  const TONE_NAMES = ['SDR', 'HDR look', 'HDR'];
  const AUTO_MAX = 2; // Auto never picks Anime by itself.

  VU.hdrScreen = () => matchMedia('(dynamic-range: high)').matches;

  class Enhancer {
    constructor(video, getSettings, onFail) {
      this.video = video;
      this.getSettings = getSettings;
      this.onFail = onFail;
      this.overlay = new VU.Overlay(video, () => this.draw());
      this.backend = null;
      this.alive = true;
      this.busy = false;
      this.errors = 0;
      this.attempt = 0;          // consecutive recovery attempts (drives backoff)
      this.recovering = false;
      this.okSince = 0;
      this.lastError = null;
      this.canvasUsed = false;   // canvas already holds a context of some kind
      this.autoTier = 1;
      this.ceiling = AUTO_MAX;
      this.ceilingUntil = 0;
      this.lastSwitch = 0;
      this.calm = 0;
      this.win = { start: performance.now(), frames: 0, missed: 0 };
      this.lastPresented = null;
      this.lastMedia = null;
      this.lastDropped = null;
      this.videoFps = 30;
      this.missRatio = 0;
      this.info = null;
      this.hudAt = 0;
      this.onFrame = this.onFrame.bind(this);
    }

    get state() {
      return this.backend ? 'active' : 'recovering';
    }

    async init() {
      this.video.requestVideoFrameCallback(this.onFrame);
      try {
        await this.createBackend();
      } catch (e) {
        this.recover(e);
        return;
      }
      if (this.alive) await this.draw();
    }

    // WebGPU uses the page's shared device, so this normally creates no new
    // GPU context at all. WebGL2 is the fallback, rate-limited per page.
    async createBackend() {
      let backend = null;
      const now = performance.now();
      if (VU.forceBackend !== 'webgl2' && !((VU.webgpuBlockedUntil || 0) > now)) {
        try {
          if (this.canvasUsed && this.canvasKind !== 'webgpu') this.overlay.replaceCanvas();
          backend = await VU.WebGPUBackend.create(this.overlay.canvas);
          this.canvasUsed = true;
          this.canvasKind = 'webgpu';
        } catch (e) {
          // Don't hammer WebGPU: try it again in a minute.
          VU.webgpuBlockedUntil = performance.now() + 60000;
          this.lastError = `WebGPU: ${e.message}`;
          console.info('[VU] WebGPU unavailable, trying WebGL2:', e.message);
        }
      }
      if (!backend) {
        const t = performance.now();
        VU.glCreates = (VU.glCreates || []).filter((x) => t - x < 60000);
        if (VU.glCreates.length >= 3) throw new Error('Too many GPU context requests; waiting before trying again');
        VU.glCreates.push(t);
        if (this.canvasUsed) this.overlay.replaceCanvas();
        this.canvasUsed = true;
        this.canvasKind = 'webgl2';
        backend = VU.WebGL2Backend.create(this.overlay.canvas);
      }
      if (!this.alive) { backend.destroy(); return; }
      backend.onLost = () => this.recover(new Error('GPU device lost'));
      this.backend = backend;
    }

    // GPU device/context lost, repeated errors, or no GPU access right now:
    // keep retrying with backoff (0.5 s ... 60 s). Never gives up for good,
    // because Chrome lifts its GPU blocks after a while.
    async recover(err) {
      if (!this.alive || this.recovering) return;
      this.recovering = true;
      if (err) this.lastError = err.message || String(err);
      const hard = this.backend?.name === 'WebGPU' && /repeated/.test(this.lastError || '');
      this.backend?.destroy();
      this.backend = null;
      this.overlay.hide(); // show the site's own video, not a frozen frame
      if (hard) VU.resetGpuDevice?.();
      const delays = [500, 2000, 5000, 15000, 30000, 60000];
      while (this.alive) {
        const d = delays[Math.min(this.attempt, delays.length - 1)];
        this.attempt++;
        console.info(`[VU] GPU recovery attempt ${this.attempt} in ${d / 1000}s (${this.lastError})`);
        await new Promise((r) => setTimeout(r, d));
        if (!this.alive) break;
        try {
          await this.createBackend();
          if (this.backend) break;
        } catch (e) {
          this.lastError = e.message;
        }
      }
      this.recovering = false;
      this.errors = 0;
      this.okSince = performance.now();
      if (this.alive) this.draw();
    }

    // Running on WebGL2 only because WebGPU was unavailable earlier: once the
    // block has expired, move back to WebGPU (at most every 2 minutes).
    async maybeUpgrade() {
      const now = performance.now();
      if (this.backend?.name !== 'WebGL2' || VU.forceBackend === 'webgl2' || this.upgrading) return;
      if ((VU.webgpuBlockedUntil || 0) > now || now - (this.lastUpgradeTry || 0) < 120000) return;
      this.upgrading = true;
      this.lastUpgradeTry = now;
      try {
        const canvas = document.createElement('canvas');
        const next = await VU.WebGPUBackend.create(canvas);
        if (!this.alive || this.backend?.name !== 'WebGL2') { next.destroy(); return; }
        const old = this.backend;
        this.overlay.adoptCanvas(canvas);
        this.canvasKind = 'webgpu';
        next.onLost = () => this.recover(new Error('GPU device lost'));
        this.backend = next;
        old.destroy();
        console.info('[VU] switched back to WebGPU');
        this.draw();
      } catch (e) {
        VU.webgpuBlockedUntil = performance.now() + 60000;
      } finally {
        this.upgrading = false;
      }
    }

    fail(reason, err) {
      console.warn(`[VU] disabling on this video (${reason}):`, err?.message || err);
      this.onFail(this.video, reason, err);
    }

    tierFor(s) {
      return s.tier === 'auto' ? this.autoTier : (TIER_IDS[s.tier] ?? 1);
    }

    toneFor(s) {
      const hdrOK = this.backend.supportsHdr;
      switch (s.hdrMode) {
        case 'sdr': return 1;
        case 'hdr': return hdrOK ? 2 : 1;
        case 'auto': return hdrOK && VU.hdrScreen() ? 2 : 1;
        default: return 0;
      }
    }

    async draw() {
      if (!this.alive || !this.backend) return;
      if (this.busy) { this.win.missed++; return; }
      const s = this.getSettings();
      const g = this.overlay.update(s.maxOutput);
      if (!g || !g.visible) return;
      const o = {
        tier: this.tierFor(s), tone: this.toneFor(s),
        sharp: +s.sharpness, peak: +s.hdrPeak, strength: +s.hdrStrength,
        compare: !!s.compare, outW: g.outW, outH: g.outH,
      };
      this.busy = true;
      try {
        await this.backend.render(this.video, o);
        this.errors = 0;
        this.info = o;
        this.win.frames++;
        // After a minute of clean rendering, the next failure starts the backoff over.
        if (this.attempt && performance.now() - this.okSince > 60000) { this.attempt = 0; this.lastError = null; }
        this.maybeUpgrade();
      } catch (e) {
        if (e && e.name === 'SecurityError') {
          this.fail('cross-origin', e);
        } else if (this.video.readyState < 2) {
          // Source switching (ad, quality change, next video): not a GPU problem.
        } else if (++this.errors >= 3) {
          console.warn('[VU] repeated render errors, recovering:', e);
          this.recover(new Error(`repeated render errors: ${e?.message || e}`));
        } else {
          console.warn('[VU] render error:', e);
        }
      } finally {
        this.busy = false;
      }
    }

    onFrame(now, meta) {
      if (!this.alive) return;
      this.video.requestVideoFrameCallback(this.onFrame);
      if (this.lastPresented != null) {
        const gap = meta.presentedFrames - this.lastPresented - 1;
        if (gap > 0 && gap < 30) this.win.missed += gap;
        if (gap === 0 && this.lastMedia != null) {
          const d = meta.mediaTime - this.lastMedia;
          if (d > 0.004 && d < 0.2) this.videoFps = this.videoFps * 0.9 + (1 / d) * 0.1;
        }
      }
      this.lastPresented = meta.presentedFrames;
      this.lastMedia = meta.mediaTime;
      this.draw();
      this.evalAuto(now);
      this.updateHud(now);
    }

    // Auto tier: every 2 s, step down when frames are being missed or GPU time
    // exceeds half the frame budget; step up after ~10 s of headroom. A tier
    // that was just stepped down from is locked out for 60 s (no flapping).
    evalAuto(now) {
      const w = this.win;
      if (now - w.start < 2000) return;
      const q = this.video.getVideoPlaybackQuality?.();
      let dropped = 0;
      if (q) {
        if (this.lastDropped != null) dropped = Math.max(0, q.droppedVideoFrames - this.lastDropped);
        this.lastDropped = q.droppedVideoFrames;
      }
      this.win = { start: now, frames: 0, missed: 0 };
      // Throttled/background periods (hidden tab, occluded window) deliver
      // frames in bursts and report everything as dropped: not our GPU cost.
      const perSec = (w.frames * 1000) / (now - w.start);
      if (document.hidden || w.frames < 10 || perSec < this.videoFps * 0.5) return;
      const miss = (w.missed + dropped) / Math.max(1, w.frames + w.missed + dropped);
      this.missRatio = miss;
      if (this.getSettings().tier !== 'auto') return;

      const budget = 1000 / Math.max(24, Math.min(this.videoFps, 120));
      const gpu = this.backend?.gpuMs;
      const load = gpu != null ? gpu / budget : null;
      const slow = miss > 0.05 || (load != null && load > 0.5);
      const roomy = miss < 0.01 && (load == null || load < 0.2);
      if (slow) {
        this.calm = 0;
        if (this.autoTier > 0 && now - this.lastSwitch > 3000) {
          this.ceiling = this.autoTier - 1;
          this.ceilingUntil = now + 60000;
          this.autoTier--;
          this.lastSwitch = now;
        }
      } else if (roomy) {
        if (++this.calm >= 5) {
          this.calm = 0;
          const cap = now < this.ceilingUntil ? this.ceiling : AUTO_MAX;
          if (this.autoTier < cap) { this.autoTier++; this.lastSwitch = now; }
        }
      } else {
        this.calm = 0;
      }
    }

    updateHud(now, force) {
      const s = this.getSettings();
      if (!s.stats || !this.backend) { this.overlay.setHud(null); return; }
      if (!force && now - this.hudAt < 500) return;
      this.hudAt = now;
      const o = this.info;
      if (!o) return;
      const b = this.backend;
      const lines = [
        `${b.name}${b.f16 ? ' · fp16' : ''} · ${TIER_NAMES[o.tier]}${s.tier === 'auto' ? ' (auto)' : ''}`,
        `${this.video.videoWidth}×${this.video.videoHeight} → ${o.outW}×${o.outH}`,
        `${TONE_NAMES[o.tone]}${o.tone === 2 ? ` · peak ${o.peak}×` : ''}${VU.hdrScreen() ? ' · HDR screen' : ''}`,
        `${b.gpuMs != null ? `GPU ${b.gpuMs.toFixed(2)} ms · ` : ''}${this.videoFps.toFixed(0)} fps · missed ${(this.missRatio * 100).toFixed(1)}%`,
      ];
      this.overlay.setHud(lines.join('\n'));
    }

    refresh() {
      this.draw().then(() => this.updateHud(performance.now(), true));
    }

    status() {
      const o = this.info;
      return {
        state: this.state, error: this.lastError, attempt: this.attempt,
        backend: this.backend?.name, fp16: !!this.backend?.f16,
        tier: o ? TIER_NAMES[o.tier] : null,
        tone: o ? TONE_NAMES[o.tone] : null,
        src: `${this.video.videoWidth}×${this.video.videoHeight}`,
        out: o ? `${o.outW}×${o.outH}` : null,
        gpuMs: this.backend?.gpuMs ?? null,
        hdrCapable: !!this.backend?.supportsHdr,
      };
    }

    destroy() {
      this.alive = false;
      this.backend?.destroy();
      this.backend = null;
      this.overlay.destroy();
    }
  }

  VU.Enhancer = Enhancer;
})();
