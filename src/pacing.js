// Frame pacing for frame generation (CPU only). Maps each display refresh
// (requestAnimationFrame) to a point on the video's own timeline, shown one
// source frame late so the frame after it is already rendered, and picks the
// history pair + phase t to show.
//
// Clock: requestVideoFrameCallback gives, per frame, the wall time it is
// expected on screen and its media time; their offset (at the playback rate)
// is the media clock, smoothed.
//
// Multiplier N (2, 3, 4): t is rounded to multiples of 1/N, unless N x fps is
// above the refresh rate, where every refresh gets its exact phase (that is
// smoother than any fixed N there). Infinity = Match display.
(() => {
  const VU = (globalThis.__VU ||= {});

  class Pacer {
    constructor() {
      this.vsync = 1000 / 60;
      this.lastTs = 0;
      this.deltas = [];
      this.reset();
      this.takeStats();
    }

    reset() {
      this.offset = null;    // wall ms - media ms / rate
      this.lastKey = null;
      this.lastPresentTs = 0;
      this.lastTarget = null;
    }

    // Per video frame (requestVideoFrameCallback metadata).
    onVideoFrame(meta, rate, fps) {
      if (!meta || meta.expectedDisplayTime == null) return;
      const o = meta.expectedDisplayTime - (meta.mediaTime * 1000) / rate;
      const frameMs = 1000 / Math.max(1, fps) / rate;
      if (this.offset == null || Math.abs(o - this.offset) > 2 * frameMs) this.offset = o;
      else this.offset += 0.05 * (o - this.offset);
    }

    // Per display refresh: keeps the refresh interval estimate current.
    tick(ts) {
      if (this.lastTs) {
        const d = ts - this.lastTs;
        if (d > 2 && d < 60) {
          this.deltas.push(d);
          if (this.deltas.length > 31) this.deltas.shift();
          if (this.deltas.length >= 5) {
            const s = [...this.deltas].sort((a, b) => a - b);
            this.vsync = s[s.length >> 1];
          }
        }
      }
      this.lastTs = ts;
      this.st.ticks++;
    }

    get refreshHz() { return 1000 / this.vsync; }

    // Media seconds the picture is held back by.
    delay(fps) { return 1.2 / Math.max(1, fps); }

    // Wall-clock ms of the delay added by frame generation.
    delayMs(fps, rate) { return (this.delay(fps) * 1000) / Math.max(0.05, rate); }

    // Distinct new frames per source frame that can actually be shown.
    effective(mult, fps) {
      return Math.max(1, Math.min(mult, this.refreshHz / Math.max(1, fps)));
    }

    // frames: [{ seq, m }] oldest first. Returns { a, b, t } when the canvas
    // should change, or null.
    pick(ts, frames, fps, rate, mult) {
      if (!frames.length || this.offset == null) return null;
      const d = 1 / Math.max(1, fps);
      const disp = ts + this.vsync;                    // when this update is seen
      let target = ((disp - this.offset) * rate) / 1000 - this.delay(fps);
      // Never step back in time: clock jitter would otherwise flip the phase
      // back and forth across a rounding boundary (visible stutter).
      if (this.lastTarget != null && target < this.lastTarget && target > this.lastTarget - 0.5) target = this.lastTarget;
      this.lastTarget = target;
      const newest = frames[frames.length - 1];
      let a, b, t;
      if (target >= newest.m) {
        if (target > newest.m + 0.15 * d) this.st.starved++;
        a = b = newest.seq; t = 0;
      } else if (target <= frames[0].m) {
        a = b = frames[0].seq; t = 0;
      } else {
        let i = frames.length - 2;
        while (i > 0 && frames[i].m > target) i--;
        const A = frames[i], B = frames[i + 1];
        const span = B.m - A.m;
        t = (target - A.m) / span;
        if (span > 3.5 * d) t = t < 0.5 ? 0 : 1;   // a gap: don't invent motion across it
        else if (mult * fps <= this.refreshHz * 1.05) t = Math.round(t * mult) / mult;
        if (t <= 0) { a = b = A.seq; t = 0; } else if (t >= 1) { a = b = B.seq; t = 0; } else { a = A.seq; b = B.seq; }
      }
      const key = `${a}|${b}|${t.toFixed(4)}`;
      if (key === this.lastKey) return null;
      this.lastKey = key;
      this.st.presents++;
      // Pacing: how evenly spaced (in wall time) the distinct frames are.
      if (this.lastPresentTs) {
        const s = ts - this.lastPresentTs;
        if (s > 0 && s < 250) { this.st.n++; this.st.sum += s; this.st.sq += s * s; }
      }
      this.lastPresentTs = ts;
      return { a, b, t };
    }

    forget() { this.lastKey = null; }

    // Counters since the last call: refreshes, presents, starved refreshes,
    // and the relative spread of the time between distinct shown frames.
    takeStats() {
      const st = this.st;
      this.st = { ticks: 0, presents: 0, starved: 0, n: 0, sum: 0, sq: 0 };
      if (!st) return null;
      const mean = st.n ? st.sum / st.n : 0;
      const sd = st.n > 1 ? Math.sqrt(Math.max(0, st.sq / st.n - mean * mean)) : 0;
      return { ...st, jitter: mean > 0 ? sd / mean : 0 };
    }
  }

  VU.Pacer = Pacer;
})();
