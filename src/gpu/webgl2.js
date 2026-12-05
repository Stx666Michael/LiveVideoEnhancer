// WebGL2 fallback backend (ANGLE -> Metal on macOS, D3D11 on Windows).
// Same passes as WebGPU; no true-HDR output (the HDR look works).
(() => {
  const VU = (globalThis.__VU ||= {});

  class WebGL2Backend {
    static create(canvas) {
      const gl = canvas.getContext('webgl2', {
        alpha: false, depth: false, stencil: false, antialias: false,
        premultipliedAlpha: false, preserveDrawingBuffer: false,
        powerPreference: 'high-performance',
      });
      if (!gl) throw new Error('WebGL2 not available');
      return new WebGL2Backend(canvas, gl);
    }

    constructor(canvas, gl) {
      this.name = 'WebGL2';
      this.canvas = canvas;
      this.gl = gl;
      this.f16 = false;
      this.supportsHdr = false;
      this.gpuMs = null;
      this.lost = false;
      this.onLost = null;
      this.u = new Float32Array(16);
      this.progs = new Map();
      this.tex = {};
      this.float = !!gl.getExtension('EXT_color_buffer_float');
      this.vao = gl.createVertexArray();
      this.videoTex = this.makeTex();
      this.videoW = 0;
      this.videoH = 0;
      this.onCtxLost = (e) => {
        e.preventDefault();
        if (this.destroyed) return;
        this.lost = true;
        console.warn('[VU] WebGL context lost');
        this.onLost?.();
      };
      canvas.addEventListener('webglcontextlost', this.onCtxLost);
    }

    makeTex() {
      const gl = this.gl;
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }

    program(kind, tier) {
      const key = `${kind}|${tier}`;
      let p = this.progs.get(key);
      if (p) return p;
      const gl = this.gl;
      const sh = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
          const log = gl.getShaderInfoLog(s);
          gl.deleteShader(s);
          throw new Error(`GLSL ${key}: ${log}`);
        }
        return s;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, VU.GLSL.VS));
      gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, VU.GLSL[kind]({ tier })));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(`GLSL link ${key}: ${gl.getProgramInfoLog(prog)}`);
      gl.useProgram(prog);
      ['uT0', 'uT1', 'uT2'].forEach((n, i) => {
        const loc = gl.getUniformLocation(prog, n);
        if (loc) gl.uniform1i(loc, i);
      });
      p = { prog, uP: gl.getUniformLocation(prog, 'uP[0]') || gl.getUniformLocation(prog, 'uP') };
      this.progs.set(key, p);
      return p;
    }

    target(name, w, h) {
      const t = this.tex[name];
      if (t && t.w === w && t.h === h) return t;
      const gl = this.gl;
      if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }
      const tex = this.makeTex();
      gl.texStorage2D(gl.TEXTURE_2D, 1, this.float ? gl.RGBA16F : gl.RGBA8, w, h);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!ok) {
        gl.deleteTexture(tex); gl.deleteFramebuffer(fbo);
        if (this.float) { this.float = false; this.tex = {}; return this.target(name, w, h); }
        throw new Error('Framebuffer incomplete');
      }
      return (this.tex[name] = { tex, fbo, w, h });
    }

    draw(p, fbo, w, h, textures) {
      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, w, h);
      gl.useProgram(p.prog);
      gl.uniform4fv(p.uP, this.u);
      textures.forEach((t, i) => {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, t);
      });
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    render(video, o) {
      const gl = this.gl;
      if (this.lost || gl.isContextLost()) throw new Error('WebGL context lost');
      const sw = video.videoWidth ?? video.displayWidth;
      const sh = video.videoHeight ?? video.displayHeight;
      if (!sw || !sh || (video.readyState !== undefined && video.readyState < 2)) return;

      // Upload the current video frame (throws SecurityError if cross-origin).
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      if (sw !== this.videoW || sh !== this.videoH) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, sw, sh, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
        this.videoW = sw; this.videoH = sh;
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
      }

      const tone = o.tone === 2 ? 1 : o.tone; // no extended-range canvas in WebGL
      // No networks here: they fall back to the matching EASU flavour.
      const method = o.up === 'cnn' ? o.netFallback : o.up;
      const tier = { off: 1, perf: 0, easu: 1, easuQ: 2, easuA: 3 }[method] ?? 1;
      const sharp = method === 'off' ? 0 : o.sharp;
      const scaleUp = o.outW > sw || o.outH > sh;
      const useUp = method !== 'off' && tier > 0 && scaleUp;
      this.used = { method, net: null, scale: Math.max(o.outW / sw, o.outH / sh), upscaled: useUp || (method === 'perf' && scaleUp) };
      const lw = Math.ceil(sw / 8), lh = Math.ceil(sh / 8);
      const pre = this.target('pre', sw, sh);
      const lum = this.target('lum', lw, lh);
      const up = useUp ? this.target('up', o.outW, o.outH) : null;

      const u = this.u;
      u[0] = sw; u[1] = sh; u[2] = o.outW; u[3] = o.outH;
      u[4] = sharp; u[5] = tone; u[6] = o.peak; u[7] = o.strength;
      u[8] = o.compare ? 1 : 0; u[9] = 0; u[10] = scaleUp ? 1 : 0; u[11] = 0;
      u[12] = lw; u[13] = lh;
      u[14] = useUp ? o.outW : sw; u[15] = useUp ? o.outH : sh; // size of the final pass's main image

      gl.bindVertexArray(this.vao);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);

      // Uniforms carry the *output* size for every pass; pre/lum use SRC only.
      this.draw(this.program('pre', tier), pre.fbo, sw, sh, [this.videoTex]);
      if (tone > 0) this.draw(this.program('lum', tier), lum.fbo, lw, lh, [pre.tex]);
      if (useUp) this.draw(this.program('up', tier), up.fbo, o.outW, o.outH, [pre.tex]);
      if (this.canvas.width !== o.outW || this.canvas.height !== o.outH) {
        this.canvas.width = o.outW; this.canvas.height = o.outH;
      }
      this.draw(this.program('final', tier), null, o.outW, o.outH, [useUp ? up.tex : pre.tex, pre.tex, lum.tex]);
    }

    destroy() {
      this.destroyed = true;
      this.canvas.removeEventListener('webglcontextlost', this.onCtxLost);
      this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }

  VU.WebGL2Backend = WebGL2Backend;
})();
