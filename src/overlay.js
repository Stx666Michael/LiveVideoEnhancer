// Canvas overlay placed exactly over a <video>'s picture (respecting
// letterboxing / object-fit), sized in device pixels, click-through so the
// site's own controls keep working.
(() => {
  const VU = (globalThis.__VU ||= {});
  const CAPS = { 1440: [2560, 1440], 2160: [3840, 2160], native: [8192, 8192] };

  class Overlay {
    constructor(video, onChange) {
      this.video = video;
      this.onChange = onChange || (() => {});
      this.visible = true;
      this.hud = null;
      this.canvas = this.makeCanvas();
      this.ro = new ResizeObserver(() => this.onChange());
      this.ro.observe(video);
      this.io = new IntersectionObserver((entries) => {
        const was = this.visible;
        this.visible = entries[entries.length - 1].isIntersecting;
        if (this.visible && !was) this.onChange();
      });
      this.io.observe(video);
    }

    // Swap in a canvas that already has a GPU context (used when switching backends).
    adoptCanvas(c) {
      const old = this.canvas;
      this.canvas = this.makeCanvas(c);
      old.remove();
    }

    makeCanvas(existing) {
      const c = existing || document.createElement('canvas');
      c.setAttribute('aria-hidden', 'true');
      c.dataset.vuOverlay = '';
      c.style.cssText = 'position:absolute;left:0;top:0;width:0;height:0;margin:0;padding:0;border:0;' +
        'pointer-events:none;display:block;max-width:none;max-height:none;transform:none;opacity:1;';
      this.video.insertAdjacentElement('afterend', c);
      this.styles = {};
      return c;
    }

    replaceCanvas() {
      const old = this.canvas;
      this.canvas = this.makeCanvas();
      old.remove();
      return this.canvas;
    }

    css(el, cache, k, v) {
      if (cache[k] !== v) { el.style[k] = v; cache[k] = v; }
    }

    // Returns { outW, outH, visible } or null when the video can't be covered.
    // capToSource: never draw more pixels than the video has (upscaling off;
    // the browser stretches the canvas to fit).
    update(maxOutput, capToSource) {
      const v = this.video, c = this.canvas;
      const vw = v.videoWidth, vh = v.videoHeight;
      if (!vw || !vh || !v.isConnected) return null;
      if (document.fullscreenElement === v) { this.css(c, this.styles, 'visibility', 'hidden'); return null; }
      // Sites sometimes re-parent the video; follow it.
      if (c.previousElementSibling !== v) v.insertAdjacentElement('afterend', c);

      const r = v.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) return null;
      const cs = getComputedStyle(v);
      let cw = r.width, ch = r.height;
      const fit = cs.objectFit;
      if (fit === 'contain' || fit === 'scale-down' || fit === 'cover') {
        const s = fit === 'cover' ? Math.max(r.width / vw, r.height / vh) : Math.min(r.width / vw, r.height / vh);
        cw = vw * s; ch = vh * s;
      } else if (fit === 'none') {
        cw = vw; ch = vh;
      }
      const ox = (r.width - cw) / 2, oy = (r.height - ch) / 2;

      // Position relative to the canvas's containing block.
      const op = c.offsetParent;
      let bx, by;
      if (op && !(op === document.body && getComputedStyle(op).position === 'static')) {
        const pr = op.getBoundingClientRect();
        bx = pr.left + op.clientLeft - op.scrollLeft;
        by = pr.top + op.clientTop - op.scrollTop;
      } else {
        bx = -window.scrollX; by = -window.scrollY;
      }
      const left = r.left + ox - bx, top = r.top + oy - by;

      const S = this.styles;
      this.css(c, S, 'visibility', 'visible');
      this.css(c, S, 'left', `${left}px`);
      this.css(c, S, 'top', `${top}px`);
      this.css(c, S, 'width', `${cw}px`);
      this.css(c, S, 'height', `${ch}px`);
      this.css(c, S, 'clipPath', ox < 0 || oy < 0 ? `inset(${Math.max(0, -oy)}px ${Math.max(0, -ox)}px)` : 'none');
      this.css(c, S, 'zIndex', cs.zIndex === 'auto' ? 'auto' : cs.zIndex);
      this.css(c, S, 'borderRadius', cs.borderRadius);

      const dpr = window.devicePixelRatio || 1;
      let w = Math.max(1, Math.round(cw * dpr)), h = Math.max(1, Math.round(ch * dpr));
      let [mw, mh] = CAPS[maxOutput] || CAPS[2160];
      if (h > w) [mw, mh] = [mh, mw];
      const k = Math.min(1, mw / w, mh / h, capToSource ? Math.min(vw / w, vh / h) : 1);
      if (k < 1) { w = Math.max(1, Math.round(w * k)); h = Math.max(1, Math.round(h * k)); }
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;

      if (this.hud) {
        this.hud.style.left = `${left + 8}px`;
        this.hud.style.top = `${top + 8}px`;
        this.hud.style.zIndex = cs.zIndex === 'auto' ? '2147483646' : String(+cs.zIndex + 1);
      }
      return { outW: w, outH: h, visible: this.visible };
    }

    hide() {
      this.css(this.canvas, this.styles, 'visibility', 'hidden');
      this.setHud(null);
    }

    setHud(text) {
      if (text == null) {
        this.hud?.remove();
        this.hud = null;
        return;
      }
      if (!this.hud) {
        this.hud = document.createElement('div');
        this.hud.style.cssText = 'position:absolute;pointer-events:none;font:11px/1.35 ui-monospace,Menlo,Consolas,monospace;' +
          'color:#e8ffe8;background:rgba(0,0,0,.62);padding:4px 7px;border-radius:4px;white-space:pre;';
        this.canvas.insertAdjacentElement('afterend', this.hud);
      }
      if (this.hud.textContent !== text) this.hud.textContent = text;
    }

    destroy() {
      this.ro.disconnect();
      this.io.disconnect();
      this.canvas.remove();
      this.hud?.remove();
    }
  }

  VU.Overlay = Overlay;
})();
