// One Enhancer drives one <video>: picks a GPU backend, renders once per new
// video frame (requestVideoFrameCallback), adapts the Auto tier to measured
// cost, and shows the optional stats HUD. With frame generation on, each
// video frame is rendered into history and a requestAnimationFrame loop
// shows generated frames in between (src/pacing.js picks which).
(() => {
  const VU = (globalThis.__VU ||= {});
  // Upscale ladders, best first. Auto steps down by measured cost.
  const LADDERS = {
    auto: [
      { up: 'cnn', net: 'fsrcnnx16', fb: 'easuQ' },
      { up: 'cnn', net: 'fsrcnnx8', fb: 'easuQ' },
      { up: 'easu' },
      { up: 'perf' },
    ],
    quality: [{ up: 'cnn', net: 'fsrcnnx16', fb: 'easuQ' }, { up: 'cnn', net: 'fsrcnnx8', fb: 'easuQ' }],
    anime: [{ up: 'cnn', net: 'a4kM', fb: 'easuA' }, { up: 'easuA' }],
    fast: [{ up: 'easu' }],
    performance: [{ up: 'perf' }],
  };
  const METHOD_NAMES = { off: 'Off', perf: 'Performance', easu: 'Fast (EASU)', easuQ: 'EASU + cleanup', easuA: 'EASU anime' };
  const TONE_NAMES = ['SDR', 'HDR look', 'HDR'];
  // Frame generation: tier indices into VU.FG_TIERS (0 Performance,
  // 1 Balanced, 2 Quality). Auto steps down this ladder.
  const FG_LADDER = [2, 1, 0];
  const FG_FIXED = { performance: 0, balanced: 1, quality: 2 };
  const MULTS = [2, 3, 4, Infinity];
  const multIndex = (v) => (v === 'display' ? 3 : Math.max(0, MULTS.indexOf(+v)));
  const multLabel = (m) => (m === Infinity ? 'Match display' : `${m}×`);
  // Ladder step to start the next video on this page at.
  VU.lastStep ||= {};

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
      this.step = null;          // index into the current ladder
      this.floor = 0;            // best step allowed right now (no flapping)
      this.floorUntil = 0;
      this.sourceHdr = false;    // the video itself is already HDR (PQ/HLG)
      this.hdrCheckAt = 0;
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
      // Frame generation.
      this.pacer = VU.Pacer ? new VU.Pacer() : null;
      this.raf = 0;
      this.onRaf = this.onRaf.bind(this);
      this.lastFrameAt = 0;
      this.fgStep = null;        // index into FG_LADDER (Auto)
      this.fgFloor = 0;
      this.fgFloorUntil = 0;
      this.fgCap = null;         // Auto quality only: multiplier cap (index into MULTS), null = none
      this.fgCapUntil = 0;
      this.fgSlow = 0;           // consecutive slow windows (one spike doesn't cap)
      this.fgStats = null;
      this.fgLoad = null;
      this.audioState = null;
      this.audioBusy = false;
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

    ladder(s) {
      return LADDERS[s.upscaleMode] || LADDERS.auto;
    }

    upFor(s) {
      if (!s.upscaleEnabled) return { up: 'off' };
      const L = this.ladder(s);
      if (this.step == null || this.stepMode !== s.upscaleMode) {
        this.stepMode = s.upscaleMode;
        this.step = Math.min(VU.lastStep[s.upscaleMode] ?? 0, L.length - 1);
      }
      const r = L[Math.min(this.step, L.length - 1)];
      return r.net === 'a4kM' && s.animeRestore ? { ...r, net: 'a4kMr' } : r;
    }

    toneFor(s) {
      if (!s.hdrEnabled || this.sourceHdr) return 0;
      const hdrOK = this.backend.supportsHdr;
      switch (s.hdrMode) {
        case 'sdr': return 1;
        case 'hdr': return hdrOK ? 2 : 1;
        default: return hdrOK && VU.hdrScreen() ? 2 : 1;
      }
    }

    // Already-HDR video (PQ / HLG) is left alone by the HDR stage.
    checkSourceHdr(now) {
      if (now - this.hdrCheckAt < 3000 || typeof VideoFrame === 'undefined') return;
      this.hdrCheckAt = now;
      try {
        const vf = new VideoFrame(this.video);
        const t = vf.colorSpace?.transfer;
        vf.close();
        this.sourceHdr = t === 'pq' || t === 'hlg';
      } catch {
        // No frame yet, or unreadable: keep the last answer.
      }
    }

    async draw() {
      if (!this.alive || !this.backend) return;
      if (this.busy) { this.win.missed++; return; }
      const s = this.getSettings();
      const g = this.overlay.update(s.maxOutput, !s.upscaleEnabled);
      if (!g || !g.visible) return;
      this.checkSourceHdr(performance.now());
      const up = this.upFor(s);
      const o = {
        up: up.up, net: up.net || null, netFallback: up.fb || 'easuQ',
        sharp: +s.sharpness, tone: this.toneFor(s),
        peak: +s.hdrPeak, headroom: +s.displayPeak > 0 ? +s.displayPeak : +s.hdrPeak,
        reach: +s.hdrReach, shaping: +s.hdrShaping, boost: +s.hdrColorBoost,
        wide: +s.hdrWideColor, lights: +s.hdrColorLights, strength: +s.hdrStrength,
        engine: s.hdrEngine === 'neural' ? 'neural' : 'classic', neuralStrength: +s.hdrNeuralStrength,
        compare: !!s.compare, outW: g.outW, outH: g.outH,
        fg: s.fgEnabled && this.backend.fg && this.pacer ? {
          tier: this.fgTierFor(s),
          engine: s.fgEngine === 'neural' ? 'neural' : 'search',
          m: this.lastMedia ?? this.video.currentTime,
          maxGap: 3.5 / Math.max(1, this.videoFps),
        } : null,
      };
      this.busy = true;
      try {
        await this.backend.render(this.video, o);
        if (this.backend.fgLive) {
          if (this.video.paused) this.presentNewest();
          else this.startLoop();
        }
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
      // A jump in media time (seek, loop, source switch): start frame
      // generation's history over.
      if (this.lastMedia != null &&
        (meta.mediaTime < this.lastMedia - 1e-3 || meta.mediaTime > this.lastMedia + 4 / Math.max(1, this.videoFps))) {
        this.onSeek();
      }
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
      this.lastFrameAt = now;
      this.pacer?.onVideoFrame(meta, this.video.playbackRate || 1, this.videoFps);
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
      const ps = this.pacer?.takeStats();
      if (ps) {
        const secs = (now - w.start) / 1000;
        this.fgStats = { pps: ps.presents / secs, starve: ps.ticks ? ps.starved / ps.ticks : 0, jitter: ps.jitter };
      }
      this.updateAudio();
      // Throttled/background periods (hidden tab, occluded window) deliver
      // frames in bursts and report everything as dropped: not our GPU cost.
      const perSec = (w.frames * 1000) / (now - w.start);
      if (document.hidden || w.frames < 10 || perSec < this.videoFps * 0.5) return;
      const miss = (w.missed + dropped) / Math.max(1, w.frames + w.missed + dropped);
      this.missRatio = miss;
      const s = this.getSettings();
      if (this.backend?.fgLive) { this.evalAutoFg(now, s, miss, this.fgStats || {}); return; }
      const L = this.ladder(s);
      if (!s.upscaleEnabled || L.length < 2) return;

      const budget = 1000 / Math.max(24, Math.min(this.videoFps, 120));
      const gpu = this.backend?.gpuMs;
      const load = gpu != null ? gpu / budget : null;
      // With GPU timing, decide on GPU load alone: frames lost while the GPU has
      // time to spare (busy page, throttled tab) can't be fixed by a lighter
      // upscaler. Without timing, missed frames are the only signal.
      const slow = load != null ? load > 0.5 : miss > 0.05;
      const roomy = load != null ? load < 0.2 : miss < 0.01;
      if (slow) {
        this.calm = 0;
        if (this.step < L.length - 1 && now - this.lastSwitch > 3000) {
          this.step++;
          this.floor = this.step;
          this.floorUntil = now + 60000;
          this.lastSwitch = now;
          VU.lastStep[s.upscaleMode] = this.step;
        }
      } else if (roomy) {
        if (++this.calm >= 5) {
          this.calm = 0;
          const best = now < this.floorUntil ? this.floor : 0;
          if (this.step > best) {
            this.step--;
            this.lastSwitch = now;
            VU.lastStep[s.upscaleMode] = this.step;
          }
        }
      } else {
        this.calm = 0;
      }
    }

    // ---------- frame generation ----------
    fgTierFor(s) {
      if (s.fgQuality in FG_FIXED) return FG_FIXED[s.fgQuality];
      if (this.fgStep == null) this.fgStep = Math.min(VU.lastFgStep ?? 0, FG_LADDER.length - 1);
      return FG_LADDER[this.fgStep];
    }

    // Multiplier in use: the one chosen in the popup. Only with Auto quality
    // may it be capped, as the last step when the GPU can't keep up.
    multFor(s) {
      const req = multIndex(s.fgMultiplier);
      const auto = !(s.fgQuality in FG_FIXED);
      return MULTS[auto && this.fgCap != null ? Math.min(req, this.fgCap) : req];
    }

    startLoop() {
      if (!this.raf && this.alive) this.raf = requestAnimationFrame(this.onRaf);
    }

    stopLoop() {
      if (this.raf) cancelAnimationFrame(this.raf);
      this.raf = 0;
    }

    onRaf(ts) {
      this.raf = 0;
      const b = this.backend;
      if (!this.alive || !b?.fgLive) return;
      if (this.video.paused || this.video.ended) { this.presentNewest(); return; }
      // Hidden, scrolled away, or no new video frame for a second (buffering):
      // stop; the next video frame (onFrame -> draw) restarts the loop.
      if (!this.overlay.visible || document.hidden || performance.now() - this.lastFrameAt > 1000) return;
      this.raf = requestAnimationFrame(this.onRaf);
      this.pacer.tick(ts);
      const s = this.getSettings();
      const p = this.pacer.pick(ts, b.fg.frames, this.videoFps, this.video.playbackRate || 1, this.multFor(s));
      if (p) this.present(p.a, p.b, p.t, s);
    }

    present(a, bSeq, t, s = this.getSettings()) {
      try {
        this.backend.present(a, bSeq, t, { compare: !!s.compare });
      } catch (e) {
        if (++this.errors >= 3) {
          console.warn('[VU] repeated present errors, recovering:', e);
          this.recover(new Error(`repeated render errors: ${e?.message || e}`));
        }
      }
    }

    presentNewest() {
      const fr = this.backend?.fg?.frames;
      if (!fr?.length) return;
      const n = fr[fr.length - 1];
      this.present(n.seq, n.seq, 0);
      this.pacer?.forget();
    }

    onSeek() {
      this.backend?.fg?.reset();
      this.pacer?.reset();
    }

    // Opt-in audio delay matching the picture's (Web Audio).
    updateAudio() {
      if (!VU.AudioSync) return;
      const s = this.getSettings();
      const want = !!(s.fgEnabled && s.fgAudioSync && this.backend?.fgLive);
      if (want && !this.audioBusy && this.audioState !== 'on') {
        this.audioBusy = true;
        VU.AudioSync.attach(this.video).then((r) => { this.audioState = r; }).finally(() => { this.audioBusy = false; });
      }
      const sec = want ? this.pacer.delayMs(this.videoFps, this.video.playbackRate || 1) / 1000 : 0;
      VU.AudioSync.setDelay(this.video, sec);
    }

    // Auto with frame generation on: decides on total GPU load per second
    // (source frames + generated frames). When slow, steps down whichever of
    // frame generation / upscaling costs more, only for the ones set to Auto.
    // With Auto quality, the multiplier is capped as the last step (after two
    // slow checks in a row) and raised again as soon as the next one up fits.
    evalAutoFg(now, s, miss, st) {
      const b = this.backend, fps = this.videoFps;
      const L = this.ladder(s);
      const upCan = s.upscaleEnabled && L.length > 1 && this.step < L.length - 1;
      const fgAuto = !(s.fgQuality in FG_FIXED);
      const fgCan = fgAuto && this.fgStep < FG_LADDER.length - 1;
      const req = multIndex(s.fgMultiplier);
      if (!fgAuto || (this.fgCap != null && this.fgCap >= req)) this.fgCap = null;
      const cur = this.fgCap != null ? this.fgCap : req;
      let load = null, costUp = 0, costFg = 0;
      if (b.gpuMs != null) {
        costUp = b.gpuMs * fps;
        costFg = (b.flowMs || 0) * fps + (b.fg?.presentMs || 0) * (st.pps || 0);
        load = (costUp + costFg) / 1000;
      }
      this.fgLoad = load;
      const starve = st.starve || 0;
      // Without GPU timing, only our own late frames count: the video's
      // dropped-frame count includes the browser's own drops.
      const slow = load != null ? load > 0.6 : starve > 0.05;
      const roomy = load != null ? load < 0.25 : (miss < 0.01 && starve < 0.005);
      this.fgSlow = slow ? this.fgSlow + 1 : 0;

      // Capped: raise the multiplier as soon as the next one up would fit.
      if (this.fgCap != null && !slow && now > this.fgCapUntil) {
        const ok = load != null
          ? load + ((b.fg?.presentMs || 0) * (this.ppsAt(cur + 1, fps) - this.ppsAt(cur, fps))) / 1000 < 0.5
          : roomy;
        if (ok) {
          this.fgCap = cur + 1 >= req ? null : cur + 1;
          this.fgCapUntil = now + 10000;
          this.lastSwitch = now;
          this.calm = 0;
          return;
        }
      }

      if (slow) {
        this.calm = 0;
        if (now - this.lastSwitch <= 3000) return;
        if (fgCan && (costFg >= costUp || !upCan)) {
          this.fgStep++;
          this.fgFloor = this.fgStep;
          this.fgFloorUntil = now + 60000;
          VU.lastFgStep = this.fgStep;
        } else if (upCan) {
          this.step++;
          this.floor = this.step;
          this.floorUntil = now + 60000;
          VU.lastStep[s.upscaleMode] = this.step;
        } else if (fgAuto && cur > 0 && this.fgSlow >= 2) {
          this.fgCap = cur - 1;
          this.fgCapUntil = now + 10000;
        } else {
          return;
        }
        this.lastSwitch = now;
      } else if (roomy) {
        if (++this.calm < 5) return;
        this.calm = 0;
        if (s.upscaleEnabled && this.step > (now < this.floorUntil ? this.floor : 0)) {
          this.step--;
          VU.lastStep[s.upscaleMode] = this.step;
        } else if (fgAuto && this.fgStep > (now < this.fgFloorUntil ? this.fgFloor : 0)) {
          this.fgStep--;
          VU.lastFgStep = this.fgStep;
        } else {
          return;
        }
        this.lastSwitch = now;
      } else {
        this.calm = 0;
      }
    }

    // Generated frames per second shown at multiplier index i.
    ppsAt(i, fps) {
      return Math.min(MULTS[Math.min(i, MULTS.length - 1)] * fps, this.pacer.refreshHz);
    }

    // Frame generation for the popup's status panel: what runs, or why not.
    fgInfo() {
      const s = this.getSettings();
      if (!s.fgEnabled || !this.backend) return null;
      const b = this.backend;
      if (!b.fg || b.fg.failed || !b.fgLive) return { note: this.fgLabel(false) };
      const fps = this.videoFps;
      const want = MULTS[multIndex(s.fgMultiplier)];
      const m = this.multFor(s);
      const st = this.fgStats;
      return {
        mode: multLabel(want) + (m !== want ? ` → ${multLabel(m)}` : ''),
        tier: VU.FG_TIERS[b.fg.tier].name,
        motion: this.motionLabel(false),
        auto: !(s.fgQuality in FG_FIXED),
        out: st ? Math.round(st.pps) : Math.round(fps * this.pacer.effective(m, fps)),
      };
    }

    // Short frame-generation summary (HUD) and the HUD lines.
    fgLabel(long) {
      const s = this.getSettings();
      if (!s.fgEnabled) return null;
      const b = this.backend;
      if (!b) return null;
      if (!b.fg) return 'needs WebGPU (running on WebGL2)';
      if (b.fg.failed) return 'unavailable (shader error, see console)';
      if (!b.fgLive) return 'preparing…';
      const fps = this.videoFps;
      const want = MULTS[multIndex(s.fgMultiplier)];
      const m = this.multFor(s);
      const tier = VU.FG_TIERS[b.fg.tier].name + (s.fgQuality in FG_FIXED ? '' : ' (auto)');
      const st = this.fgStats;
      const out = st ? Math.round(st.pps) : Math.round(fps * this.pacer.effective(m, fps));
      const head = `${multLabel(want)}${m !== want ? ` → ${multLabel(m)} (auto)` : ''} ${tier} · ${fps.toFixed(0)} → ${out} fps`;
      if (!long) return head;
      const ms = [];
      if (b.flowMs != null) ms.push(`flow ${b.flowMs.toFixed(2)} ms`);
      const motion = this.motionLabel(true);
      if (motion) ms.push(motion);
      if (b.fg.presentMs != null) ms.push(`present ${b.fg.presentMs.toFixed(2)} ms`);
      if (this.fgLoad != null) ms.push(`GPU busy ${(this.fgLoad * 100).toFixed(0)}%`);
      const d = this.pacer.delayMs(fps, this.video.playbackRate || 1);
      let audio = '';
      if (s.fgAudioSync) {
        audio = this.audioState === 'on' ? ' · audio synced'
          : this.audioState === 'waiting' || !this.audioState ? ' · audio sync: click the page once'
          : ` · audio sync off: ${this.audioState}`;
      }
      return [
        `Frame gen ${head} @ ${this.pacer.refreshHz.toFixed(0)} Hz`,
        `${ms.join(' · ')}${ms.length ? ' · ' : ''}delay ${d.toFixed(0)} ms${audio}`,
        st ? `starved ${(st.starve * 100).toFixed(1)}% · frame spacing ±${(st.jitter * 100).toFixed(0)}%` : null,
      ].filter(Boolean).join('\n');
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
        `${b.name}${b.f16 ? ' · fp16' : ''} · Upscale: ${this.upLabel()}${s.upscaleEnabled && s.upscaleMode === 'auto' ? ' (auto)' : ''}`,
        `${this.video.videoWidth}×${this.video.videoHeight} → ${o.outW}×${o.outH}`,
        `${this.toneLabel()}${VU.hdrScreen() ? ' · HDR screen' : ''}`,
        `${b.gpuMs != null ? `GPU ${b.gpuMs.toFixed(2)} ms · ` : ''}${this.videoFps.toFixed(0)} fps · missed ${(this.missRatio * 100).toFixed(1)}%`,
      ];
      const fg = this.fgLabel(true);
      if (fg) lines.push(fg.startsWith('Frame gen ') ? fg : `Frame gen: ${fg}`);
      this.overlay.setHud(lines.join('\n'));
    }

    upLabel() {
      const u = this.backend?.used;
      if (!u || !u.method) return '—';
      if (u.method === 'cnn') return VU.NETS[u.net]?.label || u.net;
      if (u.method !== 'off' && u.upscaled === false) return 'Not needed (output ≤ video size)';
      const s = this.getSettings();
      const want = this.ladder(s)[this.step ?? 0];
      const wantsNet = s.upscaleEnabled && want?.up === 'cnn' && u.scale >= 1.3;
      if (wantsNet && this.backend?.name !== 'WebGPU') return `${METHOD_NAMES[u.method]} (networks need WebGPU)`;
      return METHOD_NAMES[u.method] + (wantsNet ? ' (network loading)' : '');
    }

    toneLabel() {
      const s = this.getSettings();
      if (s.hdrEnabled && this.sourceHdr) return 'HDR off: video is already HDR';
      const o = this.info;
      if (!o) return '—';
      const hr = +s.displayPeak > 0 ? ` · display ${(+s.displayPeak).toFixed(1)}×` : '';
      return TONE_NAMES[o.tone] + (o.tone === 2 ? ` · ${this.engineLabel(o)} · peak ${o.peak}×${hr}` : '');
    }

    // Frame generation's motion engine when Neural is chosen, and why it isn't
    // running yet. long: with the network's GPU time (in the flow time).
    motionLabel(long) {
      const fg = this.backend?.fg;
      const st = fg?.netState;
      if (!st) return null;
      if (st === 'failed') return 'Neural unavailable (see console)';
      if (st === 'loading') return 'Neural loading';
      return long && fg.netMs != null ? `FlowNet ${fg.netMs.toFixed(2)} ms` : 'Neural';
    }

    // HDR engine in use (true HDR only), and why not the chosen one.
    engineLabel(o) {
      const b = this.backend;
      if (o.engine !== 'neural') return 'Classic';
      if (!b?.itm) return 'Classic (Neural needs WebGPU)';
      if (b.itm.failed()) return 'Classic (Neural unavailable, see console)';
      if (b.hdrEngine !== 'neural') return 'Classic (Neural loading)';
      return 'Neural' + (b.itm.ms != null ? ` ${b.itm.ms.toFixed(2)} ms` : '');
    }

    refresh() {
      this.draw().then(() => this.updateHud(performance.now(), true));
    }

    status() {
      const o = this.info;
      return {
        state: this.state, error: this.lastError, attempt: this.attempt,
        backend: this.backend?.name, fp16: !!this.backend?.f16,
        tier: o ? this.upLabel() : null,
        tone: o ? this.toneLabel() : null,
        src: `${this.video.videoWidth}×${this.video.videoHeight}`,
        out: o ? `${o.outW}×${o.outH}` : null,
        gpuMs: this.backend?.gpuMs ?? null,
        hdrCapable: !!this.backend?.supportsHdr,
        fps: Math.round(this.videoFps),
        upscaleOn: !!this.getSettings().upscaleEnabled,
        upAuto: this.getSettings().upscaleMode === 'auto',
        hdrOn: !!this.getSettings().hdrEnabled,
        fg: this.fgLabel(false),
        fgInfo: this.fgInfo(),
      };
    }

    destroy() {
      this.alive = false;
      this.stopLoop();
      VU.AudioSync?.setDelay(this.video, 0);
      this.backend?.destroy();
      this.backend = null;
      this.overlay.destroy();
    }
  }

  VU.Enhancer = Enhancer;
})();
