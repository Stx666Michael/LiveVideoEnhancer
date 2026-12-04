// HDR analysis passes (WebGPU) and the per-pixel HDR functions used by the
// final pass (src/shaders/wgsl.js).
//
// Analysis, per frame:
//   ana1  pre -> ~480 wide     r: linear luminance, g: highlight mask,
//                               b: clipped mask, a: log2 luminance
//   ana2  ana1 -> 1/4          same channels, tent-weighted 4x downsample
//   ana3  ana2 -> 1/4
//   ana4  ana3 -> 1/4          (~8x5)
//   scene: whole-frame average of ana3, eased over ~0.7 s, snapping on cuts
//          (ping-pong with last frame's value).
// (Smoothing the maps themselves over time was tried and measured worse:
// it lags behind moving lights. The tent-weighted taps already keep a moving
// light's measurement steady.)
//
// The final pass uses these to decide how much each pixel brightens:
// highlights get expanded toward the peak, big bright areas and bright scenes
// less, isolated lights (bright vs. their surroundings) more, clipped areas
// are shaped like light sources, and skin, midtones and shadows stay put.
(() => {
  const VU = (globalThis.__VU ||= {});

  VU.anaSizes = (w, h) => {
    const s1 = w >= h ? [480, Math.max(1, Math.round((480 * h) / w))] : [Math.max(1, Math.round((480 * w) / h)), 480];
    const q = (s) => [Math.max(1, Math.ceil(s[0] / 4)), Math.max(1, Math.ceil(s[1] / 4))];
    const s2 = q(s1), s3 = q(s2), s4 = q(s3);
    return [s1, s2, s3, s4];
  };

  const COMMON = `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
const LUMW = vec3f(0.2126, 0.7152, 0.0722);
fn toLin(c: vec3f) -> vec3f {
  let a = max(c, vec3f(0.0));
  return select(pow((a + 0.055) / 1.055, vec3f(2.4)), a / 12.92, a <= vec3f(0.04045));
}
fn maxc(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
// Brightness that drives expansion: half luminance, half max channel, so
// saturated lights count as bright too.
fn drive(lin: vec3f) -> f32 { return mix(dot(lin, LUMW), maxc(lin), 0.5); }
fn clipped(lin: vec3f) -> f32 { return smoothstep(0.85, 0.95, maxc(lin)); }
const TENT = array<f32, 4>(1.0, 3.0, 3.0, 1.0);
`;

  // pre -> ana1. 4x4 bilinear taps with tent weights over a 2x2-texel
  // footprint: steady as things move across the texel grid.
  const ana1 = () => `${COMMON}
struct T { dt: f32, reset: f32, w1: f32, h1: f32 };
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<uniform> t: T;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(src));
  let out = floor(pos.xy);
  var tent = TENT;
  var acc = vec4f(0.0);
  // Output texel footprint in source pixels.
  let ratio = size / vec2f(t.w1, t.h1);
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let o = (vec2f(f32(i), f32(j)) - 1.5) * 0.5;
      let uv = (out + 0.5 + o) * ratio / size;
      let lin = toLin(textureSampleLevel(src, samp, uv, 0.0).rgb);
      let y = dot(lin, LUMW);
      acc += tent[i] * tent[j] * vec4f(y, smoothstep(0.45, 0.85, drive(lin)), clipped(lin), log2(y + 1e-4));
    }
  }
  return acc / 64.0;
}`;

  // 4x downsample: 4x4 bilinear taps on texel corners (each averages 2x2).
  const down = () => `${COMMON}
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(src));
  let center = (floor(pos.xy) + 0.5) * 4.0;
  var tent = TENT;
  var acc = vec4f(0.0);
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let o = (vec2f(f32(i), f32(j)) - 1.5) * 2.0;
      acc += tent[i] * tent[j] * textureSampleLevel(src, samp, (center + o) / size, 0.0);
    }
  }
  return acc / 64.0;
}`;

  const scene = () => `${COMMON}
struct T { dt: f32, reset: f32, p0: f32, p1: f32 };
@group(0) @binding(0) var cur: texture_2d<f32>;
@group(0) @binding(1) var prev: texture_2d<f32>;
@group(0) @binding(2) var<uniform> t: T;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let d = vec2i(textureDimensions(cur));
  var s = vec2f(0.0);
  for (var y = 0; y < d.y; y++) {
    for (var x = 0; x < d.x; x++) { s += textureLoad(cur, vec2i(x, y), 0).rg; }
  }
  let c = s / f32(d.x * d.y);
  let q = textureLoad(prev, vec2i(0), 0).rg;
  let slow = 1.0 - exp(-t.dt / 0.7);
  let cut = 0.6 * smoothstep(0.05, 0.2, abs(c.x - q.x));
  let a = select(max(slow, cut), 1.0, t.reset > 0.5);
  return vec4f(mix(q, c, a), 0.0, 1.0);
}`;

  // Functions for the final pass. Needs: samp, ana1..ana4,
  // sceneT, P (Params), LUMW, toLin, maxc.
  const finalFns = `
fn drive2(lin: vec3f, lean: f32) -> f32 { return mix(dot(lin, LUMW), maxc(lin), lean); }
fn clippedH(lin: vec3f) -> f32 { return smoothstep(0.85, 0.95, maxc(lin)); }

// Joint-bilateral fetch: the 4 nearest texels of a low-res map, weighted by
// how close their log-luminance (alpha) is to this pixel's. Keeps a big bright
// area's statistics from bleeding onto its dark neighbours and vice versa
// (no glow or dark halos at edges).
fn jbs(t: texture_2d<f32>, uv: vec2f, ly: f32) -> vec4f {
  if (P.pad0 > 0.5) { return textureSampleLevel(t, samp, uv, 0.0); } // test A/B: plain bilinear
  let size = vec2f(textureDimensions(t));
  let q = uv * size - 0.5;
  let b = floor(q);
  let fr = q - b;
  let lim = vec2i(size) - vec2i(1);
  var acc = vec4f(0.0);
  var ws = 0.0;
  for (var j = 0; j < 2; j++) {
    for (var i = 0; i < 2; i++) {
      let v = textureLoad(t, clamp(vec2i(b) + vec2i(i, j), vec2i(0), lim), 0);
      let wb = select(1.0 - fr.x, fr.x, i == 1) * select(1.0 - fr.y, fr.y, j == 1);
      let d = (v.a - ly) / 1.5;
      let w = wb * exp(-d * d) + 1e-4;
      acc += v * w;
      ws += w;
    }
  }
  return acc / ws;
}

// Skin tones (gamma-encoded input): narrow orange hue band, wide saturation band.
fn skinMask(c: vec3f) -> f32 {
  let mx = maxc(c);
  let mn = min(c.r, min(c.g, c.b));
  let ch = mx - mn;
  if (ch < 0.001 || c.r < c.g || c.g < c.b) { return 0.0; }
  let hue = 60.0 * (c.g - c.b) / ch;
  let hueW = smoothstep(2.0, 10.0, hue) * (1.0 - smoothstep(38.0, 52.0, hue));
  let s = ch / mx;
  let satW = smoothstep(0.10, 0.22, s) * (1.0 - smoothstep(0.80, 0.95, s));
  return hueW * satW * smoothstep(0.08, 0.20, mx);
}

// Oklab (Ottosson), linear BT.709 in/out.
fn cbrt3(v: vec3f) -> vec3f { return sign(v) * pow(abs(v), vec3f(1.0 / 3.0)); }
fn toOklab(c: vec3f) -> vec3f {
  let lms = vec3f(dot(c, vec3f(0.4122214708, 0.5363325363, 0.0514459929)),
                  dot(c, vec3f(0.2119034982, 0.6806995451, 0.1073969566)),
                  dot(c, vec3f(0.0883024619, 0.2817188376, 0.6299787005)));
  let l = cbrt3(lms);
  return vec3f(dot(l, vec3f(0.2104542553, 0.7936177850, -0.0040720468)),
               dot(l, vec3f(1.9779984951, -2.4285922050, 0.4505937099)),
               dot(l, vec3f(0.0259040371, 0.7827717662, -0.8086757660)));
}
fn fromOklab(o: vec3f) -> vec3f {
  let l = vec3f(o.x + 0.3963377774 * o.y + 0.2158037573 * o.z,
                o.x - 0.1055613458 * o.y - 0.0638541728 * o.z,
                o.x - 0.0894841775 * o.y - 1.2914855480 * o.z);
  let c = l * l * l;
  return vec3f(dot(c, vec3f(4.0767416621, -3.3077115913, 0.2309699292)),
               dot(c, vec3f(-1.2684380046, 2.6097574011, -0.3413193965)),
               dot(c, vec3f(-0.0041960863, -0.7034186147, 1.7076147010)));
}

// How much brighter this pixel gets (multiplier on linear light).
//   d: drive brightness 0..1, coverage: 0 isolated light .. 1 big bright area,
//   scene: smoothed frame luminance.
fn expansionGain(d: f32, coverage: f32, scene: f32) -> f32 {
  let x = clamp((d - 0.2) / 0.8, 0.0, 1.0);
  let reach = clamp(P.reach + 0.15 * (1.0 - smoothstep(0.03, 0.15, scene)), 0.0, 1.0);
  let t = pow(x, mix(4.0, 1.5, reach));
  let sceneScale = mix(1.0, 0.6, smoothstep(0.10, 0.45, scene));
  let areaScale = mix(1.0, 0.45 - 0.1 * P.shaping, coverage);
  return 1.0 + (P.peak - 1.0) * sceneScale * areaScale * t;
}

// Soft knee into the display's maximum: slope 1 at the knee, never above h.
// Only when the brightest value we can make is above what the display shows.
fn rollOff(c: vec3f) -> vec3f {
  let h = P.headroom;
  let knee = 0.75 * h;
  let m = maxc(c);
  if (P.peak * (1.0 + P.boost) <= h || m <= knee) { return c; }
  let a = h - knee;
  let m2 = knee + a * (1.0 - exp(-(m - knee) / a));
  return c * (m2 / m);
}

// SDR -> HDR for one pixel. g: gamma-encoded BT.709 (after sharpen/deband).
// Returns linear Display P3, 1.0 = SDR white.
fn hdrExpand(g: vec3f, uv: vec2f) -> vec3f {
  let lin = toLin(g);
  let y = dot(lin, LUMW);
  let ly = log2(y + 1e-4);
  let skin = skinMask(g);

  // Size of the bright area around this pixel (about a quarter of the frame).
  // Pixels inside a sizeable bright area (its ~1/30-frame neighbourhood
  // largely highlight) read the map luma-guided, so the area's rim gets the
  // same treatment as its middle (no glowing edges). Everything else reads it
  // plainly: small lights and mid-bright neighbours would otherwise borrow a
  // nearby bright area's statistics (measured: dimmer, flickering lights).
  let inArea = smoothstep(0.3, 0.6, textureSampleLevel(ana3, samp, uv, 0.0).g);
  let hl = smoothstep(0.6, 0.9, drive2(lin, 0.5)) * inArea;
  let a4p = textureSampleLevel(ana4, samp, uv, 0.0);
  let a4 = mix(a4p, jbs(ana4, uv, ly), hl);
  var coverage = smoothstep(0.03, 0.20, a4.g);
  // Emissive cue: much brighter than its ~1/30-frame surroundings means a
  // light, not a white object. Lights are treated as isolated.
  let mean3 = textureSampleLevel(ana3, samp, uv, 0.0).r;
  let emissive = smoothstep(2.5, 8.0, y / max(mean3, 0.005)) * smoothstep(0.5, 0.8, y);
  coverage *= 1.0 - 0.6 * emissive;
  let scene = textureLoad(sceneT, vec2i(0), 0).r;

  // Blown-out regions: dimmer rim, brighter middle, like a light source.
  let d1 = smoothstep(0.5, 1.0, textureSampleLevel(ana1, samp, uv, 0.0).b);
  let d2 = smoothstep(0.5, 1.0, textureSampleLevel(ana2, samp, uv, 0.0).b);
  let d3 = smoothstep(0.5, 1.0, mix(textureSampleLevel(ana3, samp, uv, 0.0), jbs(ana3, uv, ly), hl).b);
  let d4 = smoothstep(0.5, 1.0, a4.b);
  let depth = (d1 + d2 + d3 + d4) * 0.25;
  let shape = 1.0 + 0.8 * P.shaping * clippedH(lin) * coverage * (depth - 0.5);

  // Coloured lights get a boost closer to white ones (not skin).
  let lean = mix(0.5, 1.0, P.lights * (1.0 - skin));
  var gain = max(1.0, expansionGain(drive2(lin, lean), coverage, scene) * shape);
  // Skin stays close to where it was (faces shouldn't glow); blown-out skin
  // (a highlight on a forehead) still may.
  gain = mix(gain, 1.0 + (gain - 1.0) * 0.1, smoothstep(0.0, 0.5, skin) * (1.0 - clippedH(lin)));

  // Colour in Oklab (hue-preserving): boost chroma, skip skin, and pull chroma
  // back a little as brightness grows (Hunt effect: brighter looks more
  // colourful), so boosted highlights don't turn neon.
  var lab = toOklab(lin);
  let boost = 1.0 + P.boost * (1.0 - 0.9 * skin);
  lab = vec3f(lab.x, lab.yz * boost * pow(gain, -0.08));
  let lin2 = fromOklab(lab);

  // Wide colour: vivid colours slide toward the P3 edge; greys/skin don't.
  let mx = maxc(g);
  let vivid = (mx - min(g.r, min(g.g, g.b))) / max(mx, 1e-4);
  let stretch = P.wide * smoothstep(0.3, 0.8, vivid) * (1.0 - skin);
  let p3 = max(mix(P3M * lin2, lin2, stretch), vec3f(0.0)) * gain;
  if (P.pad1 > 0.5) { return vec3f(hl, inArea, a4.g); } // test: debug view
  return rollOff(p3);
}
`;

  VU.HDR = { ana1, down, scene, finalFns };
})();
