// WGSL shader passes for the WebGPU backend (Metal on macOS, D3D12 on Windows).
//
// Passes (full-screen triangle each):
//   pre   : video (external texture) -> rgba16f at source size, rgb + luma in alpha.
//           Quality/Anime add an edge-preserving cleanup + deband.
//   up    : pre (or a network's 2x output) -> rgba16f at output size.
//           Edge-adaptive upscale (FSR 1 EASU-style).
//   final : RCAS-style sharpening (or Catmull-Rom for Performance), deband,
//           then SDR->HDR (src/shaders/hdr.js; the neural variant slices the
//           grid from src/gpu/itm.js) or the HDR look, to the canvas.
// Networks (FSRCNNX, Anime4K) run in src/gpu/cnn.js; HDR analysis passes are
// in src/shaders/hdr.js.
//
// The EASU / RCAS math follows AMD FidelityFX Super Resolution 1.0 (MIT license,
// Copyright (c) 2021 Advanced Micro Devices, Inc.). This is an independent port.
(() => {
  const VU = (globalThis.__VU ||= {});

  // Tier ids: 0 performance, 1 balanced, 2 quality, 3 anime.
  const header = (o) => `${o.f16 ? `enable f16;
alias hf = f16; alias hv2 = vec2<f16>; alias hv4 = vec4<f16>;` : `
alias hf = f32; alias hv2 = vec2<f32>; alias hv4 = vec4<f32>;`}
const TIER: u32 = ${o.tier | 0}u;
const HDR_OUT: bool = ${o.hdrOut ? 'true' : 'false'};
const LUMW = vec3f(0.2126, 0.7152, 0.0722);

// 96 bytes; packed in src/gpu/webgpu.js (packParams).
struct Params {
  srcSize: vec2f, outSize: vec2f,
  sharp: f32, toneMode: f32, peak: f32, strength: f32,
  compare: f32, frame: f32, deband: f32, headroom: f32,
  lumSize: vec2f, mainSize: vec2f,
  reach: f32, shaping: f32, boost: f32, wide: f32,
  lights: f32, pad0: f32, pad1: f32, pad2: f32,   // pad0/1: test flags; pad2: neural strength
};

struct VOut { @builtin(position) pos: vec4f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4f(p[i], 0.0, 1.0);
  return o;
}

fn luma(c: vec3f) -> f32 { return dot(c, LUMW); }

fn hash12(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
`;

  const pre = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_external;
@group(0) @binding(2) var<uniform> P: Params;

fn ld(p: vec2i) -> vec3f {
  let mx = vec2i(textureDimensions(src)) - vec2i(1);
  return textureLoad(src, clamp(p, vec2i(0), mx)).rgb;
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let ip = vec2i(pos.xy);
  var c = ld(ip);
  if (TIER >= 2u) {
    // Edge-preserving 3x3 cleanup (compression noise / mosquito artifacts).
    let cl = luma(c);
    var acc = c;
    var wsum = 1.0;
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        if (x == 0 && y == 0) { continue; }
        let n = ld(ip + vec2i(x, y));
        let d = luma(n) - cl;
        let w = exp(-d * d * 400.0) * select(0.7, 0.5, x != 0 && y != 0);
        acc += n * w;
        wsum += w;
      }
    }
    c = mix(c, acc / wsum, select(0.5, 0.75, TIER == 3u));

    // Deband: replace with a wide average only where the neighbourhood is
    // nearly flat (a banding step, not real detail).
    let a = hash12(pos.xy) * 6.2831853;
    let r = select(5.0, 8.0, TIER == 3u) * (0.5 + 0.5 * hash12(pos.yx + 17.0));
    let o1 = vec2i(round(vec2f(cos(a), sin(a)) * r));
    let o2 = vec2i(-o1.y, o1.x);
    let s1 = ld(ip + o1); let s2 = ld(ip - o1);
    let s3 = ld(ip + o2); let s4 = ld(ip - o2);
    let avg = (s1 + s2 + s3 + s4) * 0.25;
    let dm = max(max(abs(s1 - c), abs(s2 - c)), max(abs(s3 - c), abs(s4 - c)));
    let diff = max(dm.r, max(dm.g, dm.b));
    let th = select(0.010, 0.018, TIER == 3u);
    c = mix(c, avg, 1.0 - smoothstep(th * 0.5, th, diff));
  }
  return vec4f(c, luma(c));
}
`;

  const up = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var pre: texture_2d<f32>;
@group(0) @binding(2) var<uniform> P: Params;

fn L(p: vec2i) -> vec4f {
  return textureLoad(pre, clamp(p, vec2i(0), vec2i(P.srcSize) - vec2i(1)), 0);
}

// Accumulate gradient direction and edge "length" for one of the 4 center texels.
fn setF(dir: ptr<function, hv2>, len: ptr<function, hf>, w: hf,
        lA: hf, lB: hf, lC: hf, lD: hf, lE: hf) {
  let dirX = lD - lB;
  let dirY = lE - lA;
  let rX = hf(1.0) / max(max(abs(lD - lC), abs(lC - lB)), hf(0.001));
  let rY = hf(1.0) / max(max(abs(lE - lC), abs(lC - lA)), hf(0.001));
  var lx = clamp(abs(dirX) * rX, hf(0.0), hf(1.0));
  var ly = clamp(abs(dirY) * rY, hf(0.0), hf(1.0));
  lx = lx * lx;
  ly = ly * ly;
  *dir = *dir + hv2(dirX, dirY) * w;
  *len = *len + (lx + ly) * w;
}

// Anisotropic, edge-aligned windowed-Lanczos-like kernel weight.
fn easuW(off: hv2, dir: hv2, len2: hv2, lob: hf, clp: hf) -> hf {
  let v = hv2(off.x * dir.x + off.y * dir.y, off.x * (-dir.y) + off.y * dir.x) * len2;
  let d2 = min(v.x * v.x + v.y * v.y, clp);
  var wB = hf(0.4) * d2 - hf(1.0);
  var wA = lob * d2 - hf(1.0);
  wB = wB * wB;
  wA = wA * wA;
  wB = hf(1.5625) * wB - hf(0.5625);
  return wB * wA;
}

// Tier 4: Catmull-Rom (9 bilinear taps). Used after a network's 2x on
// natural video, where it resamples more faithfully than EASU.
fn catmullUp(uv: vec2f) -> vec4f {
  let sz = P.srcSize;
  let sp = uv * sz;
  let t1 = floor(sp - 0.5) + 0.5;
  let f = sp - t1;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t0 = (t1 - 1.0) / sz;
  let t3 = (t1 + 2.0) / sz;
  let t12 = (t1 + w2 / w12) / sz;
  var r = textureSampleLevel(pre, samp, vec2f(t0.x, t0.y), 0.0) * (w0.x * w0.y);
  r += textureSampleLevel(pre, samp, vec2f(t12.x, t0.y), 0.0) * (w12.x * w0.y);
  r += textureSampleLevel(pre, samp, vec2f(t3.x, t0.y), 0.0) * (w3.x * w0.y);
  r += textureSampleLevel(pre, samp, vec2f(t0.x, t12.y), 0.0) * (w0.x * w12.y);
  r += textureSampleLevel(pre, samp, t12, 0.0) * (w12.x * w12.y);
  r += textureSampleLevel(pre, samp, vec2f(t3.x, t12.y), 0.0) * (w3.x * w12.y);
  r += textureSampleLevel(pre, samp, vec2f(t0.x, t3.y), 0.0) * (w0.x * w3.y);
  r += textureSampleLevel(pre, samp, vec2f(t12.x, t3.y), 0.0) * (w12.x * w3.y);
  r += textureSampleLevel(pre, samp, t3, 0.0) * (w3.x * w3.y);
  return clamp(r, vec4f(0.0), vec4f(1.0));
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  if (TIER == 4u) { return catmullUp(pos.xy / P.outSize); }
  let pp0 = pos.xy * (P.srcSize / P.outSize) - vec2f(0.5);
  let fp = floor(pp0);
  let i = vec2i(fp);
  let pp = hv2(pp0 - fp);

  //    b c
  //  e f g h
  //  i j k l
  //    n o
  let sb = L(i + vec2i(0, -1)); let sc = L(i + vec2i(1, -1));
  let se = L(i + vec2i(-1, 0)); let sf = L(i);
  let sg = L(i + vec2i(1, 0));  let sh = L(i + vec2i(2, 0));
  let si = L(i + vec2i(-1, 1)); let sj = L(i + vec2i(0, 1));
  let sk = L(i + vec2i(1, 1));  let sl = L(i + vec2i(2, 1));
  let sn = L(i + vec2i(0, 2));  let so = L(i + vec2i(1, 2));

  let bL = hf(sb.a); let cL = hf(sc.a); let eL = hf(se.a); let fL = hf(sf.a);
  let gL = hf(sg.a); let hL = hf(sh.a); let iL = hf(si.a); let jL = hf(sj.a);
  let kL = hf(sk.a); let lL = hf(sl.a); let nL = hf(sn.a); let oL = hf(so.a);

  var dir = hv2(0.0, 0.0);
  var len = hf(0.0);
  let ox = hf(1.0) - pp.x;
  let oy = hf(1.0) - pp.y;
  setF(&dir, &len, ox * oy,     bL, eL, fL, gL, jL);
  setF(&dir, &len, pp.x * oy,   cL, fL, gL, hL, kL);
  setF(&dir, &len, ox * pp.y,   fL, iL, jL, kL, nL);
  setF(&dir, &len, pp.x * pp.y, gL, jL, kL, lL, oL);

  let dir2 = dir * dir;
  var dirR = dir2.x + dir2.y;
  let zro = dirR < hf(1.0 / 32768.0);
  dirR = select(inverseSqrt(max(dirR, hf(1.0 / 32768.0))), hf(1.0), zro);
  dir.x = select(dir.x, hf(1.0), zro);
  dir = dir * dirR;

  len = len * hf(0.5);
  if (TIER == 3u) { len = min(len * hf(1.5), hf(1.0)); } // stronger line reconstruction
  len = len * len;
  let stretch = (dir.x * dir.x + dir.y * dir.y) / max(max(abs(dir.x), abs(dir.y)), hf(0.001));
  let len2 = hv2(hf(1.0) + (stretch - hf(1.0)) * len, hf(1.0) - hf(0.5) * len);
  let lob = hf(0.5) + hf(0.21 - 0.5) * len;
  let clp = hf(1.0) / lob;

  let wb = easuW(hv2(0.0, -1.0) - pp, dir, len2, lob, clp);
  let wc = easuW(hv2(1.0, -1.0) - pp, dir, len2, lob, clp);
  let we = easuW(hv2(-1.0, 0.0) - pp, dir, len2, lob, clp);
  let wf = easuW(hv2(0.0, 0.0) - pp, dir, len2, lob, clp);
  let wg = easuW(hv2(1.0, 0.0) - pp, dir, len2, lob, clp);
  let wh = easuW(hv2(2.0, 0.0) - pp, dir, len2, lob, clp);
  let wi = easuW(hv2(-1.0, 1.0) - pp, dir, len2, lob, clp);
  let wj = easuW(hv2(0.0, 1.0) - pp, dir, len2, lob, clp);
  let wk = easuW(hv2(1.0, 1.0) - pp, dir, len2, lob, clp);
  let wl = easuW(hv2(2.0, 1.0) - pp, dir, len2, lob, clp);
  let wn = easuW(hv2(0.0, 2.0) - pp, dir, len2, lob, clp);
  let wo = easuW(hv2(1.0, 2.0) - pp, dir, len2, lob, clp);
  let wsum = wb + wc + we + wf + wg + wh + wi + wj + wk + wl + wn + wo;

  if (TIER == 1u) {
    // Balanced: edge-adaptive luma, bilinear chroma (cheaper ALU).
    var ly = (bL * wb + cL * wc + eL * we + fL * wf + gL * wg + hL * wh +
              iL * wi + jL * wj + kL * wk + lL * wl + nL * wn + oL * wo) / wsum;
    ly = clamp(ly, min(min(fL, gL), min(jL, kL)), max(max(fL, gL), max(jL, kL)));
    let bil = textureSampleLevel(pre, samp, pos.xy / P.outSize, 0.0);
    let y = f32(ly);
    return vec4f(clamp(bil.rgb + vec3f(y - bil.a), vec3f(0.0), vec3f(1.0)), y);
  }

  // Quality / Anime: full RGB reconstruction.
  var c = (hv4(sb) * wb + hv4(sc) * wc + hv4(se) * we + hv4(sf) * wf +
           hv4(sg) * wg + hv4(sh) * wh + hv4(si) * wi + hv4(sj) * wj +
           hv4(sk) * wk + hv4(sl) * wl + hv4(sn) * wn + hv4(so) * wo) / wsum;
  c = clamp(c, hv4(min(min(sf, sg), min(sj, sk))), hv4(max(max(sf, sg), max(sj, sk))));
  return vec4f(c);
}
`;

  const final = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var mainT: texture_2d<f32>;
@group(0) @binding(2) var preT: texture_2d<f32>;
@group(0) @binding(3) var ana1: texture_2d<f32>;
@group(0) @binding(4) var ana2: texture_2d<f32>;
@group(0) @binding(5) var ana3: texture_2d<f32>;
@group(0) @binding(6) var ana4: texture_2d<f32>;
@group(0) @binding(7) var sceneT: texture_2d<f32>;
@group(0) @binding(8) var<uniform> P: Params;

// Linear BT.709 -> linear Display P3.
const P3M = mat3x3f(vec3f(0.8225, 0.0332, 0.0171),
                    vec3f(0.1774, 0.9669, 0.0724),
                    vec3f(0.0, 0.0, 0.9108));

fn maxc(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
fn tapM(uv: vec2f) -> vec3f { return textureSampleLevel(mainT, samp, uv, 0.0).rgb; }
fn SP(uv: vec2f) -> vec3f { return textureSampleLevel(preT, samp, uv, 0.0).rgb; }

// The main image at this output position. Drawn smaller than it is (a
// network's 2x output below 2x, or the video itself in a small player), it is
// averaged over one output pixel with an n x n grid of bilinear taps instead
// of point-ish bilinear, so it doesn't alias. n follows the ratio (2..8 per
// axis), keeping taps at most one source texel apart up to 8x.
fn S(uv: vec2f) -> vec3f {
  let r = P.mainSize / P.outSize;
  if (max(r.x, r.y) > 1.05) {
    let n = vec2i(clamp(ceil(r), vec2f(2.0), vec2f(8.0)));
    let st = 1.0 / (vec2f(n) * P.outSize);
    let o = uv - 0.5 / P.outSize + 0.5 * st;
    var acc = vec3f(0.0);
    for (var j = 0; j < n.y; j++) {
      for (var i = 0; i < n.x; i++) { acc += tapM(o + vec2f(f32(i), f32(j)) * st); }
    }
    return acc / f32(n.x * n.y);
  }
  return tapM(uv);
}

// 9-tap Catmull-Rom using bilinear taps.
fn catmull(uv: vec2f) -> vec3f {
  let sz = P.srcSize;
  let sp = uv * sz;
  let t1 = floor(sp - 0.5) + 0.5;
  let f = sp - t1;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t0 = (t1 - 1.0) / sz;
  let t3 = (t1 + 2.0) / sz;
  let t12 = (t1 + w2 / w12) / sz;
  var r = SP(vec2f(t0.x, t0.y)) * (w0.x * w0.y);
  r += SP(vec2f(t12.x, t0.y)) * (w12.x * w0.y);
  r += SP(vec2f(t3.x, t0.y)) * (w3.x * w0.y);
  r += SP(vec2f(t0.x, t12.y)) * (w0.x * w12.y);
  r += SP(t12) * (w12.x * w12.y);
  r += SP(vec2f(t3.x, t12.y)) * (w3.x * w12.y);
  r += SP(vec2f(t0.x, t3.y)) * (w0.x * w3.y);
  r += SP(vec2f(t12.x, t3.y)) * (w12.x * w3.y);
  r += SP(t3) * (w3.x * w3.y);
  return r;
}

fn perf(uv: vec2f) -> vec3f {
  // Video drawn smaller than it is: Catmull-Rom would alias; the main image
  // is the video here, so take the box-filtered one.
  if (any(P.srcSize > P.outSize * 1.05)) { return S(uv); }
  let cr = catmull(uv);
  let bil = SP(uv);
  return clamp(cr + (cr - bil) * (P.sharp * 0.8), vec3f(0.0), vec3f(1.0));
}

// Robust contrast-adaptive sharpening (FSR 1 RCAS-style). Sharpness 0 = identity.
fn rcas(uv: vec2f) -> vec3f {
  let e = S(uv);
  if (P.sharp <= 0.0) { return e; }
  let px = 1.0 / P.outSize;
  let b = S(uv + vec2f(0.0, -px.y));
  let d = S(uv + vec2f(-px.x, 0.0));
  let f = S(uv + vec2f(px.x, 0.0));
  let h = S(uv + vec2f(0.0, px.y));
  let mn4 = min(min(b, d), min(f, h));
  let mx4 = max(max(b, d), max(f, h));
  let hitMin = min(mn4, e) / max(4.0 * mx4, vec3f(1e-4));
  let hitMax = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, vec3f(-1e-4));
  let l3 = max(-hitMin, hitMax);
  var lobe = max(-0.1875, min(max(l3.r, max(l3.g, l3.b)), 0.0)) * P.sharp;

  let bL = luma(b); let dL = luma(d); let eL = luma(e); let fL = luma(f); let hL = luma(h);
  let mxL = max(max(max(bL, dL), eL), max(fL, hL));
  let mnL = min(min(min(bL, dL), eL), min(fL, hL));
  let rng = mxL - mnL;
  let nz = clamp(abs(0.25 * (bL + dL + fL + hL) - eL) / max(rng, 1e-4), 0.0, 1.0);
  lobe *= 1.0 - 0.5 * nz;                                       // don't amplify noise
  if (TIER == 2u) { lobe *= mix(0.7, 1.0, smoothstep(0.03, 0.15, rng)); } // detail-adaptive
  if (TIER == 3u) { lobe *= smoothstep(0.02, 0.08, rng); }       // protect flat fills

  var o = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
  if (TIER == 3u) {
    let line = smoothstep(0.12, 0.35, rng) * (1.0 - smoothstep(0.0, 0.5 * rng, eL - mnL));
    o *= 1.0 - 0.18 * line * P.sharp;
  }
  return clamp(o, vec3f(0.0), vec3f(1.0));
}

fn toLin(c: vec3f) -> vec3f {
  let a = max(c, vec3f(0.0));
  return select(pow((a + 0.055) / 1.055, vec3f(2.4)), a / 12.92, a <= vec3f(0.04045));
}
fn toGam(c: vec3f) -> vec3f {
  let a = abs(c);
  return sign(c) * select(1.055 * pow(max(a, vec3f(1e-7)), vec3f(1.0 / 2.4)) - 0.055,
                          a * 12.92, a <= vec3f(0.0031308));
}

// Interleaved gradient noise: well-spread per-pixel noise, cycled per frame.
fn ign(p: vec2f) -> f32 {
  let q = p + 5.588238 * (P.frame % 64.0);
  return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715))));
}

// Deband: where 4 samples at a random 4-16 source-pixel offset are all within
// a few 8-bit steps (a smooth gradient), use their average. Real detail fails
// the test and is kept.
fn deband(c: vec3f, uv: vec2f, pos: vec2f) -> vec3f {
  let ang = ign(pos) * 6.2831853;
  let r = 4.0 + 12.0 * ign(pos.yx + 17.0);
  let d = vec2f(cos(ang), sin(ang)) * r;
  let q = vec2f(-d.y, d.x);
  let t0 = S(uv + d / P.srcSize);
  let t1 = S(uv - d / P.srcSize);
  let t2 = S(uv + q / P.srcSize);
  let t3 = S(uv - q / P.srcSize);
  let dv = max(max(maxc(abs(t0 - c)), maxc(abs(t1 - c))), max(maxc(abs(t2 - c)), maxc(abs(t3 - c))));
  let flat = 1.0 - smoothstep(1.5 / 255.0, 3.5 / 255.0, dv);
  return mix(c, (t0 + t1 + t2 + t3) * 0.25, flat);
}

// HDR look (any screen): local tone mapping on the analysis pyramid's
// log-luminance (ana2), then vibrance.
fn lumBase(uv: vec2f) -> f32 {
  let t = 1.0 / P.lumSize;
  var s = textureSampleLevel(ana2, samp, uv, 0.0).a * 4.0;
  s += (textureSampleLevel(ana2, samp, uv + vec2f(t.x, 0.0), 0.0).a +
        textureSampleLevel(ana2, samp, uv - vec2f(t.x, 0.0), 0.0).a +
        textureSampleLevel(ana2, samp, uv + vec2f(0.0, t.y), 0.0).a +
        textureSampleLevel(ana2, samp, uv - vec2f(0.0, t.y), 0.0).a) * 2.0;
  s += textureSampleLevel(ana2, samp, uv + t, 0.0).a +
       textureSampleLevel(ana2, samp, uv - t, 0.0).a +
       textureSampleLevel(ana2, samp, uv + vec2f(t.x, -t.y), 0.0).a +
       textureSampleLevel(ana2, samp, uv + vec2f(-t.x, t.y), 0.0).a;
  return s / 16.0;
}

fn localTone(lin: vec3f, uv: vec2f, k: f32) -> vec3f {
  if (k <= 0.0) { return lin; }
  let Y = max(dot(lin, LUMW), 1e-4);
  let lY = log2(Y);
  let base = lumBase(uv);
  let detail = clamp(lY - base, -4.0, 4.0);
  let nl = mix(base, -2.47, 0.3 * k) + detail * (1.0 + 0.7 * k);
  var o = lin * clamp(exp2(nl - lY), 0.25, 4.0);
  let mx = maxc(o);
  let mn = min(o.r, min(o.g, o.b));
  let sat = (mx - mn) / max(mx, 1e-4);
  let Y2 = dot(o, LUMW);
  return max(mix(vec3f(Y2), o, 1.0 + 0.45 * k * (1.0 - sat)), vec3f(0.0));
}

fn shoulder(lin: vec3f) -> vec3f {
  let mx = maxc(lin);
  if (mx <= 0.8) { return lin; }
  let m2 = 0.8 + 0.2 * (1.0 - exp(-(mx - 0.8) / 0.2));
  return lin * (m2 / mx);
}
${VU.HDR.finalFns}${o.neural ? VU.ITM.finalFns : ''}
fn outSDR(g: vec3f, pos: vec2f) -> vec4f {
  return vec4f(clamp(g + (ign(pos) - 0.5) / 255.0, vec3f(0.0), vec3f(1.0)), 1.0);
}

// Untouched picture (compare side, HDR off): encoded for the target.
fn plain(g: vec3f, pos: vec2f) -> vec4f {
  if (HDR_OUT) { return vec4f(toGam(P3M * toLin(g)), 1.0); }
  return outSDR(g, pos);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / P.outSize;
  if (P.compare > 0.5) {
    if (abs(pos.x - P.outSize.x * 0.5) < 1.0) { return plain(vec3f(0.85), pos.xy); }
    if (uv.x < 0.5) { return plain(SP(uv), pos.xy); }
  }
  var g: vec3f;
  if (TIER == 0u) { g = perf(uv); } else { g = rcas(uv); }

  let mode = u32(P.toneMode + 0.5);
  if (mode == 0u) { return plain(g, pos.xy); }
  if (P.deband > 0.5) { g = deband(g, uv, pos.xy); }
  if (mode == 1u) {
    return outSDR(toGam(shoulder(localTone(toLin(g), uv, P.strength))), pos.xy);
  }
  // A touch of dither before expansion so stretched gradients stay smooth.
  let gd = clamp(g + (ign(pos.xy + 31.0) - 0.5) / 255.0, vec3f(0.0), vec3f(1.0));
  let hdr = ${o.neural ? 'neuralExpand' : 'hdrExpand'}(gd, uv);
  if (HDR_OUT) { return vec4f(toGam(hdr), 1.0); }
  return outSDR(toGam(min(hdr, vec3f(1.0))), pos.xy);
}
`;

  VU.WGSL = { pre, up, final };
})();
