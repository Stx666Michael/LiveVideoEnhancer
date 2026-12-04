// Runs trained upscaling networks (FSRCNNX, Anime4K CNN) on WebGPU.
//
// The networks are the authors' mpv shaders, converted once by
// tools/mpv-to-ir.mjs into JSON (third_party/*/...json). Here each pass of
// that JSON becomes a WGSL fragment shader. Intermediate textures are pooled
// by lifetime, so a 26-pass network needs only a handful of them.
//
// Output of run(): a texture at 2x the input size holding rgb + luma (alpha),
// the same layout as the 'pre' texture.
//
// Colour: FSRCNNX makes luma only. Its colour comes from "chroma from luma":
// for each source pixel a local linear model chroma = a*luma + b is fitted on
// its 3x3 neighbourhood (cflCoef), and applied at 2x with the network's luma
// (cflApply), so colour edges follow the sharp luma edges instead of being
// bilinear-soft. Anime4K M adds the same luma detail to every channel, so it
// gets the same treatment; Anime4K L predicts colour itself.
(() => {
  const VU = (globalThis.__VU ||= {});

  VU.NETS = {
    // General video. Catmull-Rom for any remaining scale: on real photos it
    // measured better than EASU after this network.
    fsrcnnx16: { label: 'FSRCNNX 16', files: ['third_party/fsrcnnx/FSRCNNX_x2_16-0-4-1.json'], cfl: true, stage2: 'catmull' },
    fsrcnnx8: { label: 'FSRCNNX 8', files: ['third_party/fsrcnnx/FSRCNNX_x2_8-0-4-1.json'], cfl: true, stage2: 'catmull' },
    // Anime / cartoons. EASU for the remaining scale (better on line art).
    a4kM: { label: 'Anime4K M', files: ['third_party/anime4k/Anime4K_Upscale_CNN_x2_M.json'], cfl: true, stage2: 'easu' },
    // Restore first: for blurry or heavily compressed anime. It repaints
    // lines, so it is opt-in: on clean sources it costs detail.
    a4kMr: { label: 'Anime4K M + Restore', files: ['third_party/anime4k/Anime4K_Restore_CNN_M.json', 'third_party/anime4k/Anime4K_Upscale_CNN_x2_M.json'], cfl: true, stage2: 'easu' },
  };

  VU.assetURL = (p) => (typeof chrome !== 'undefined' && chrome.runtime?.getURL ? chrome.runtime.getURL(p) : (VU.assetBase || '') + p);

  const irCache = new Map();
  const loadIR = (file) => {
    if (!irCache.has(file)) {
      irCache.set(file, fetch(VU.assetURL(file)).then((r) => {
        if (!r.ok) throw new Error(`could not load ${file}: ${r.status}`);
        return r.json();
      }).catch((e) => { irCache.delete(file); throw e; }));
    }
    return irCache.get(file);
  };

  const f = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
  const vec4 = (a) => `vec4f(${a.map(f).join(', ')})`;
  const mat4 = (a) => `mat4x4f(${a.map(f).join(', ')})`;

  const VS = `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
const LUMW = vec3f(0.2126, 0.7152, 0.0722);
`;

  // The network's input image: 'LUMA' / 'MAIN' and their SSA versions MAIN_1...
  const isBase = (n) => n === 'LUMA' || n === 'MAIN' || /^MAIN_\d+$/.test(n);

  // h: use half precision for the convolution maths (needs 'shader-f16').
  function convWGSL(p, h) {
    const srcs = [...new Set(p.taps.map((t) => t.src).concat(p.addMain ? [p.main] : []))];
    const tex = (n) => `t${srcs.indexOf(n)}`;
    const decl = srcs.map((n, i) => `@group(0) @binding(${i}) var t${i}: texture_2d<f32>;`).join('\n');
    const loads = new Map();
    const lines = [];
    const load = (src, off) => {
      const key = `${src}|${off[0]}|${off[1]}`;
      if (!loads.has(key)) {
        const v = `v${loads.size}`;
        const raw = `L(${tex(src)}, p + vec2i(${off[0] | 0}, ${off[1] | 0}))`;
        const val = /^MAIN/.test(src) ? `vec4f(${raw}.rgb, 1.0)` : raw;
        lines.push(`  let ${v} = ${h ? `vec4h(${val})` : val};`);
        loads.set(key, v);
      }
      return loads.get(key);
    };
    const body = [];
    for (const t of p.taps) {
      const v = load(t.src, t.off);
      const V = h ? 'vec4h' : 'vec4f';
      const x = t.act === 1 ? `max(${v}, ${V}(0.0))` : t.act === -1 ? `max(-${v}, ${V}(0.0))` : v;
      const M = h ? mat4(t.w || []).replace('mat4x4f', 'mat4x4h') : mat4(t.w || []);
      if (t.kind === 'luma') body.push(`  r += ${h ? vec4(t.w).replace('vec4f', 'vec4h') : vec4(t.w)} * ${v}.a;`);
      else if (t.kind === 'mat') body.push(`  r += ${M} * ${x};`);
      else body.push(`  r += ${x};`);
    }
    const V = h ? 'vec4h' : 'vec4f';
    let tail = '';
    if (p.prelu) tail += `  r = max(r, ${V}(0.0)) + ${V}(${p.prelu.map(f).join(', ')}) * min(r, ${V}(0.0));\n`;
    if (p.addMain) {
      tail += `  let m = L(${tex(p.main)}, p);\n  let c = vec3f(r.rgb) + m.rgb;\n  return vec4f(c, dot(c, LUMW));\n`;
    } else {
      tail += '  return vec4f(r);\n';
    }
    return `${h ? 'enable f16;\n' : ''}${VS}
${decl}
fn L(t: texture_2d<f32>, q: vec2i) -> vec4f {
  return textureLoad(t, clamp(q, vec2i(0), vec2i(textureDimensions(t)) - vec2i(1)), 0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = vec2i(pos.xy);
${lines.join('\n')}
  var r = ${h ? `vec4h(${p.bias.map(f).join(', ')})` : vec4(p.bias)};
${body.join('\n')}
${tail}}`;
  }

  // FSRCNNX: 4 channels per source pixel -> its 2x2 block (luma).
  function subpixelWGSL(p) {
    const idx = p.order === 'xy' ? 's.x * 2 + s.y' : 's.y * 2 + s.x';
    return `${VS}
@group(0) @binding(0) var t0: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let o = vec2i(pos.xy);
  let s = o % vec2i(2);
  let y = textureLoad(t0, o / 2, 0)[${idx}];
  return vec4f(y, y, y, y);
}`;
  }

  // Anime4K: per-channel residual at 2x + the input sampled bilinearly.
  function d2sWGSL(p) {
    const srcs = [...new Set(p.srcs)];
    const idx = p.order === 'yx' ? 's.y * 2 + s.x' : 's.x * 2 + s.y';
    const decl = srcs.map((n, i) => `@group(0) @binding(${i + 2}) var t${i}: texture_2d<f32>;`).join('\n');
    const ch = p.srcs.slice(0, 3).map((n) => `textureLoad(t${srcs.indexOf(n)}, o / 2, 0)[${idx}]`);
    return `${VS}
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var tmain: texture_2d<f32>;
${decl}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let o = vec2i(pos.xy);
  let s = o % vec2i(2);
  let uv = pos.xy / vec2f(textureDimensions(tmain) * 2u);
  let c = vec3f(${ch.join(', ')}) + textureSampleLevel(tmain, samp, uv, 0.0).rgb;
  return vec4f(c, dot(c, LUMW));
}`;
  }

  // Chroma from luma, step 1 (source size). Per pixel and channel, fit
  // chroma = a*luma + b on the 3x3 neighbourhood and keep the slope only as
  // far as the fit is trustworthy (r^2): graphics, text and line art have
  // colour locked to luma, natural textures mostly don't. Also records the
  // neighbourhood's chroma range for clamping.
  const CFL_COEF = `${VS}
@group(0) @binding(0) var src: texture_2d<f32>;
struct Out { @location(0) a: vec4f, @location(1) lo: vec4f, @location(2) hi: vec4f };
@fragment fn fs(@builtin(position) pos: vec4f) -> Out {
  let p = vec2i(pos.xy);
  let lim = vec2i(textureDimensions(src)) - vec2i(1);
  var sy = 0.0; var syy = 0.0; var sc = vec3f(0.0); var scc = vec3f(0.0); var syc = vec3f(0.0);
  var lo = vec3f(1e3); var hi = vec3f(-1e3);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let v = textureLoad(src, clamp(p + vec2i(x, y), vec2i(0), lim), 0);
      let c = v.rgb - vec3f(v.a);
      sy += v.a; syy += v.a * v.a; sc += c; scc += c * c; syc += c * v.a;
      lo = min(lo, c); hi = max(hi, c);
    }
  }
  let my = sy / 9.0;
  let mc = sc / 9.0;
  let vy = max(syy / 9.0 - my * my, 0.0);
  let vc = max(scc / 9.0 - mc * mc, vec3f(0.0));
  let cov = syc / 9.0 - my * mc;
  let a = cov / (vy + 1e-4);
  let r2 = clamp(cov * cov / (vy * vc + 1e-7), vec3f(0.0), vec3f(1.0));
  var o: Out;
  o.a = vec4f(a * smoothstep(vec3f(0.5), vec3f(0.9), r2), 0.0);
  o.lo = vec4f(lo, 0.0);
  o.hi = vec4f(hi, 0.0);
  return o;
}`;

  // Step 2 (2x size): bilinear colour, plus the luma-locked part of the
  // network's new detail, kept inside the local colour range.
  const CFL_APPLY = `${VS}
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var ca: texture_2d<f32>;
@group(0) @binding(3) var clo: texture_2d<f32>;
@group(0) @binding(4) var chi: texture_2d<f32>;
@group(0) @binding(5) var big: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / vec2f(textureDimensions(big));
  let y = textureLoad(big, vec2i(pos.xy), 0).a;
  let b = textureSampleLevel(src, samp, uv, 0.0);
  let a = textureSampleLevel(ca, samp, uv, 0.0).rgb;
  var c = (b.rgb - vec3f(b.a)) + a * (y - b.a);
  c = clamp(c, textureSampleLevel(clo, samp, uv, 0.0).rgb, textureSampleLevel(chi, samp, uv, 0.0).rgb);
  return vec4f(clamp(vec3f(y) + c, vec3f(0.0), vec3f(1.0)), y);
}`;

  // Simple alternative (used by other upscalers, and kept for comparison):
  // bilinear colour shifted to the network's luma.
  const SHIFT_APPLY = `${VS}
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var big: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / vec2f(textureDimensions(big));
  let y = textureLoad(big, vec2i(pos.xy), 0).a;
  let c = textureSampleLevel(src, samp, uv, 0.0);
  return vec4f(clamp(c.rgb + vec3f(y - c.a), vec3f(0.0), vec3f(1.0)), y);
}`;

  class CnnRunner {
    constructor(device, sampler) {
      this.device = device;
      this.sampler = sampler;
      this.nets = new Map(); // key -> { ready, error, chain: [{ ir, pipes: [] }] }
      // Half-precision maths in the network passes where supported (about
      // twice the throughput on Apple GPUs); storage stays 16-bit float anyway.
      this.f16 = device.features.has('shader-f16') && VU.cnnF16 !== false;
      this.pool = [];
      this.plans = new Map();
    }

    // Start loading/compiling a network; returns true once it can run.
    ready(key) {
      let n = this.nets.get(key);
      if (!n) {
        n = { ready: false, error: null, chain: null };
        this.nets.set(key, n);
        this.build(key, n).catch((e) => { n.error = e; console.warn('[VU] network unavailable:', key, e.message); });
      }
      return n.ready;
    }

    failed(key) { return !!this.nets.get(key)?.error; }

    async build(key, n) {
      const def = VU.NETS[key];
      const irs = await Promise.all(def.files.map(loadIR));
      const make = (code, formats) => {
        const module = this.device.createShaderModule({ code, label: key });
        return this.device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module, entryPoint: 'vs' },
          fragment: { module, entryPoint: 'fs', targets: formats.map((format) => ({ format })) },
          primitive: { topology: 'triangle-list' },
        });
      };
      const F = ['rgba16float'];
      n.chain = await Promise.all(irs.map(async (ir) => ({
        ir,
        pipes: await Promise.all(ir.passes.map((p) => make(
          p.op === 'conv' ? convWGSL(p, this.f16) : p.op === 'subpixel' ? subpixelWGSL(p) : d2sWGSL(p), F))),
      })));
      if (def.cfl) {
        n.cflCoef = await make(CFL_COEF, ['rgba16float', 'rgba16float', 'rgba16float']);
        n.cflApply = await make(CFL_APPLY, F);
      } else if (def.shift) {
        n.shiftApply = await make(SHIFT_APPLY, F);
      }
      n.ready = true;
    }

    // Texture plan for one network at one input size: lifetimes -> pooled textures.
    plan(key, w, h) {
      const pk = `${key}|${w}x${h}`;
      let pl = this.plans.get(pk);
      if (pl) return pl;
      // Keep plans for up to two sizes (two rounds for big scale factors).
      while (this.plans.size >= 2) {
        const [k, old] = this.plans.entries().next().value;
        old.textures.forEach((t) => t.destroy());
        this.plans.delete(k);
      }
      const n = this.nets.get(key);
      const textures = [];
      const free = [];
      const alloc = (tw, th) => {
        const i = free.findIndex((t) => t.width === tw && t.height === th);
        if (i >= 0) return free.splice(i, 1)[0];
        const t = this.device.createTexture({
          size: [tw, th], format: 'rgba16float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        textures.push(t);
        return t;
      };
      const steps = [];
      let cw = w, ch = h;
      let input = '$in'; // the pre texture
      for (const { ir, pipes } of n.chain) {
        const names = new Map([[ir.input === 'luma' ? 'LUMA' : 'MAIN', input]]);
        const reads = ir.passes.map((p) => (p.op === 'conv' ? p.taps.map((t) => t.src).concat(p.addMain ? [p.main] : [])
          : p.op === 'subpixel' ? [p.src] : p.srcs.concat([p.main])));
        const lastUse = new Map();
        reads.forEach((rs, i) => rs.forEach((r) => lastUse.set(r, i)));
        const tex = new Map(); // ssa name -> texture
        const resolve = (r) => (isBase(r) && !tex.has(r) ? names.get(ir.input === 'luma' ? 'LUMA' : 'MAIN') : tex.get(r));
        ir.passes.forEach((p, i) => {
          const big = p.op !== 'conv';
          const t = alloc(big ? cw * 2 : cw, big ? ch * 2 : ch);
          const srcs = p.op === 'conv' ? [...new Set(p.taps.map((x) => x.src).concat(p.addMain ? [p.main] : []))]
            : p.op === 'subpixel' ? [p.src] : [p.main, ...new Set(p.srcs)];
          steps.push({ pipe: pipes[i], target: t, srcs: srcs.map(resolve), sampler: p.op === 'd2s' });
          tex.set(p.save, t);
          for (const r of new Set(reads[i])) {
            if (lastUse.get(r) === i && tex.has(r) && r !== ir.output) free.push(tex.get(r));
          }
        });
        input = tex.get(ir.output);
        if (ir.scale === 2) { cw *= 2; ch *= 2; }
      }
      let out = input;
      if (n.shiftApply) {
        const o = alloc(cw, ch);
        steps.push({ pipe: n.shiftApply, target: o, srcs: ['$in', input], sampler: true });
        out = o;
      } else if (n.cflCoef) {
        const ca = alloc(w, h), lo = alloc(w, h), hi = alloc(w, h);
        steps.push({ pipe: n.cflCoef, targets: [ca, lo, hi], srcs: ['$in'] });
        const o = alloc(cw, ch);
        steps.push({ pipe: n.cflApply, target: o, srcs: ['$in', ca, lo, hi, input], sampler: true });
        out = o;
      }
      pl = { steps, textures, out, w: cw, h: ch, bgs: new Map() };
      this.plans.set(pk, pl);
      return pl;
    }

    // Encodes the network on 'pre' (rgb + luma at w x h). Returns the 2x texture.
    encode(enc, key, pre, w, h) {
      const pl = this.plan(key, w, h);
      pl.steps.forEach((s, i) => {
        let bg = pl.bgs.get(i);
        const srcTex = s.srcs.map((x) => (x === '$in' ? pre : x));
        if (!bg || bg.pre !== pre) {
          const entries = [];
          if (s.sampler) entries.push({ binding: 0, resource: this.sampler });
          srcTex.forEach((t, j) => entries.push({ binding: j + (s.sampler ? 1 : 0), resource: t.createView() }));
          bg = { pre, group: this.device.createBindGroup({ layout: s.pipe.getBindGroupLayout(0), entries }) };
          pl.bgs.set(i, bg);
        }
        const targets = s.targets || [s.target];
        const pass = enc.beginRenderPass({
          colorAttachments: targets.map((t) => ({ view: t.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } })),
        });
        pass.setPipeline(s.pipe);
        pass.setBindGroup(0, bg.group);
        pass.draw(3);
        pass.end();
      });
      return pl.out;
    }

    destroy() {
      for (const pl of this.plans.values()) pl.textures.forEach((t) => t.destroy());
      this.plans.clear();
    }
  }

  VU.CnnRunner = CnnRunner;
})();
