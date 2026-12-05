// Opt-in: delays a video's sound by the time frame generation holds its
// picture back, so speech stays in sync. Routes the element's audio through
// Web Audio (MediaElementSource -> DelayNode -> speakers).
//
// Safety:
// - Only attaches once the page's AudioContext is actually running (it needs
//   the page to have had a click or key press). Routing into a suspended
//   context would silence the video.
// - If the page already uses Web Audio on this element, the browser refuses
//   a second source; we leave it alone and report it.
// - The routing can't be undone until the page reloads; turning frame
//   generation off ramps the delay back to 0.
(() => {
  const VU = (globalThis.__VU ||= {});
  const nodes = new WeakMap();   // video -> { delay, cur } | { error }
  let ctx = null;

  const AudioSync = {
    // Returns 'on', 'waiting' (needs a click on the page) or an error text.
    async attach(video) {
      const have = nodes.get(video);
      if (have) return have.error || 'on';
      if (typeof AudioContext === 'undefined') return 'Web Audio not available';
      if (navigator.userActivation && !navigator.userActivation.hasBeenActive) return 'waiting';
      try {
        ctx ||= new AudioContext();
        if (ctx.state !== 'running') await ctx.resume();
      } catch {}
      if (!ctx || ctx.state !== 'running') return 'waiting';
      if (nodes.has(video)) return nodes.get(video).error || 'on';
      let rec;
      try {
        const src = ctx.createMediaElementSource(video);
        const delay = ctx.createDelay(1.0);
        delay.delayTime.value = 0;
        src.connect(delay).connect(ctx.destination);
        rec = { delay, cur: 0 };
      } catch (e) {
        rec = { error: e && e.name === 'InvalidStateError' ? 'the page already routes this video’s sound' : (e?.message || String(e)) };
      }
      nodes.set(video, rec);
      return rec.error || 'on';
    },

    // Eased, and only when it moved by more than 4 ms (each change bends the
    // pitch a little while it ramps).
    setDelay(video, sec) {
      const rec = nodes.get(video);
      if (!rec?.delay || !ctx) return;
      const s = Math.max(0, Math.min(0.5, sec));
      if (Math.abs(s - rec.cur) < 0.004) return;
      rec.cur = s;
      rec.delay.delayTime.setTargetAtTime(s, ctx.currentTime, 0.25);
    },

    delayOf(video) {
      const rec = nodes.get(video);
      return rec?.delay ? rec.cur : null;
    },

    attached(video) { return nodes.has(video); },
  };

  VU.AudioSync = AudioSync;
})();
