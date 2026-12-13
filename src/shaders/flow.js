// WGSL passes for frame generation (motion-compensated interpolation).
// Driven by src/gpu/framegen.js; WebGPU only. All passes are full-screen
// fragment passes (no compute, no atomics): they behave the same on Metal
// (Apple Silicon, tile-based) and D3D12 (Windows discrete/integrated GPUs).
//
// Per source frame (after the upscale/HDR 'final' pass):
//   lum0     pre.a (luma) -> rg16f working luma: r = Y, g = Y - local mean
//            (high-pass; matching on it ignores fades and brightness shifts)
//   lumDown  2x pyramid of the same (3-5 levels)
//   me       block motion search per level, coarse to fine: full search on the
//            coarsest level, then predictive candidates (parent + neighbours,
//            previous pair's vector, zero) and a small refine; sub-pixel at the
//            finest level. Runs A->B, and B->A for Balanced/Quality.
//   fb       3x3 vector median + forward/backward consistency (occlusion)
//   stat     1x1 summary: global confidence, scene cut, duplicate frame
// Per displayed frame:
//   tflow    (Balanced/Quality) motion at time t: fixed-point projection of
//            both fields, chosen by a bilateral match, with occlusion weights
//   warp     fetch A(x - t v) and B(x + (1-t) v), blend by visibility; the
//            nearest real frame on cuts and when the whole pair can't be
//            matched. Static overlays (subtitles, logos) stay still through
//            the search's preference for zero motion (and, in Quality, the
//            per-pixel choice of vector).
(() => {
  const VU = (globalThis.__VU ||= {});

  // Tier settings, shared with framegen.js. pixels: working-luma budget.
  VU.FG_TIERS = [
    { name: 'Performance', pixels: 480 * 270, refine: 1, sub: false, both: false, tflow: false },
    { name: 'Balanced', pixels: 640 * 360, refine: 1, sub: true, both: true, tflow: true },
    { name: 'Quality', pixels: 960 * 540, refine: 2, sub: true, both: true, tflow: true },
  ];

  const header = (o) => `${o.f16 ? 'enable f16;\nalias hf = f16;' : 'alias hf = f32;'}
const TIER: u32 = ${o.tier | 0}u;   // 0 performance, 1 balanced, 2 quality
struct U { a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f };
struct VOut { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4f(p[i], 0.0, 1.0);
  return o;
}
`;

  // ---------- luma pyramid ----------
  const lum0 = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u: U;   // a: src size, dst size

fn Y(p: vec2f) -> f32 { return textureSampleLevel(src, samp, p / u.a.xy, 0.0).a; }

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let r = u.a.xy / u.a.zw;
  let c = pos.xy * r;
  // Area average over the output pixel (each bilinear tap covers 2x2).
  let n = clamp(ceil(r * 0.5), vec2f(1.0), vec2f(4.0));
  var y = 0.0;
  for (var j = 0.0; j < n.y; j += 1.0) {
    for (var i = 0.0; i < n.x; i += 1.0) {
      y += Y(c + ((vec2f(i, j) + 0.5) / n - 0.5) * r);
    }
  }
  y /= n.x * n.y;
  var m = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) { m += Y(c + vec2f(f32(i), f32(j)) * r); }
  }
  return vec4f(y, y - m / 9.0, 0.0, 1.0);
}
`;

  const lumDown = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u: U;   // a: src size, dst size

fn S(p: vec2f) -> f32 { return textureSampleLevel(src, samp, p / u.a.xy, 0.0).r; }

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = floor(pos.xy) * 2.0 + 1.0;   // corner shared by the 2x2 source texels
  let y = S(c);
  var m = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) { m += S(c + vec2f(f32(i), f32(j)) * 2.0); }
  }
  return vec4f(y, y - m / 9.0, 0.0, 1.0);
}
`;

  // ---------- motion search ----------
  // One output texel per 4x4 block of the level (8x8 overlapping window).
  // Vectors are in this level's pixels.
  const me = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var X: texture_2d<f32>;     // frame the blocks are in
@group(0) @binding(2) var Yt: texture_2d<f32>;    // frame searched
@group(0) @binding(3) var par: texture_2d<f32>;   // coarser level's result
@group(0) @binding(4) var tmp: texture_2d<f32>;   // previous pair, finest level
@group(0) @binding(5) var<uniform> u: U;
@group(0) @binding(6) var net: texture_2d<f32>;   // FlowNet (neural engine): A->B xy, B->A zw, 512-px units
// a: level size, flow size
// b: parent flow size, hasParent, hasTemporal
// c: radius, lambda, subpixel, temporal scale
// d: refine rounds, zero bias, edge penalty, energy floor
// e: level px per network px (x, y), hasNet, direction (0: A->B, 1: B->A)
// Costs are relative to the block's own texture (mean |high-pass|), so
// low-contrast video is matched as reliably as crisp video.

var<private> wa: array<hf, 64>;
var<private> eA: f32;
var<private> C: vec2f;
var<private> pred: vec2f;

fn gX(p: vec2f) -> vec4f { return textureGather(1, X, samp, p / u.a.xy); }
fn gY(p: vec2f) -> vec4f { return textureGather(1, Yt, samp, p / u.a.xy); }

fn loadA() {
  var k = 0u;
  var e = 0.0;
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let g = gX(C + vec2f(f32(i * 2 - 3), f32(j * 2 - 3)));
      wa[k] = hf(g.x); wa[k + 1u] = hf(g.y); wa[k + 2u] = hf(g.z); wa[k + 3u] = hf(g.w);
      e += abs(g.x) + abs(g.y) + abs(g.z) + abs(g.w);
      k += 4u;
    }
  }
  eA = e / 64.0;
}

fn sad(v: vec2f) -> f32 {
  var s = 0.0;
  var k = 0u;
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let g = gY(C + v + vec2f(f32(i * 2 - 3), f32(j * 2 - 3)));
      let d = abs(wa[k] - hf(g.x)) + abs(wa[k + 1u] - hf(g.y)) + abs(wa[k + 2u] - hf(g.z)) + abs(wa[k + 3u] - hf(g.w));
      s += f32(d);
      k += 4u;
    }
  }
  return s / 64.0;
}

fn J(v: vec2f) -> f32 {
  var c = sad(v) / (eA + u.d.w) + u.c.y * (abs(v.x - pred.x) + abs(v.y - pred.y));
  let q = C + v;
  let ov = max(-q, vec2f(0.0)) + max(q - u.a.xy, vec2f(0.0));
  c += u.d.z * (ov.x + ov.y);
  if (v.x == 0.0 && v.y == 0.0) { c -= u.d.y; }
  return c;
}

fn para(m: f32, c: f32, p: f32) -> f32 {
  let d = m - 2.0 * c + p;
  if (d <= 1e-6) { return 0.0; }
  return clamp(0.5 * (m - p) / d, -0.5, 0.5);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  C = floor(pos.xy) * 4.0 + 2.0;
  loadA();
  var best = vec2f(0.0);
  var bc = 1e9;
  // The network's vector for this block: one more candidate on every level
  // (it finds small, fast objects the coarse-to-fine search loses).
  var hasNet = u.e.z > 0.5;
  var netV = vec2f(0.0);
  if (hasNet) {
    let nv = textureSampleLevel(net, samp, C / u.a.xy, 0.0);
    netV = round(select(nv.xy, nv.zw, u.e.w > 0.5) * u.e.xy);
    // Only where the block lands inside the other frame: at the edges the
    // network (which sees the frame at 512x288) is least reliable, and
    // content leaving the frame is better left to the search.
    let q = C + netV;
    hasNet = all(q >= vec2f(0.0)) && all(q <= u.a.xy);
  }
  if (u.b.z < 0.5) {
    // Coarsest level: exhaustive search.
    pred = vec2f(0.0);
    let R = i32(u.c.x);
    for (var dy = -R; dy <= R; dy++) {
      for (var dx = -R; dx <= R; dx++) {
        let v = vec2f(f32(dx), f32(dy));
        let c = J(v);
        if (c < bc) { bc = c; best = v; }
      }
    }
    if (hasNet) {
      let c = J(netV);
      if (c < bc) { bc = c; best = netV; }
    }
  } else {
    let pm = vec2i(u.b.xy) - 1;
    let pc = vec2i(floor(C * 0.125));
    pred = round(textureLoad(par, clamp(pc, vec2i(0), pm), 0).xy * 2.0);
    var cand = array<vec2f, 8>(
      pred,
      round(textureLoad(par, clamp(pc + vec2i(1, 0), vec2i(0), pm), 0).xy * 2.0),
      round(textureLoad(par, clamp(pc - vec2i(1, 0), vec2i(0), pm), 0).xy * 2.0),
      round(textureLoad(par, clamp(pc + vec2i(0, 1), vec2i(0), pm), 0).xy * 2.0),
      round(textureLoad(par, clamp(pc - vec2i(0, 1), vec2i(0), pm), 0).xy * 2.0),
      vec2f(0.0),
      vec2f(0.0),
      vec2f(0.0));
    var n = 6;
    if (u.b.w > 0.5) {
      let td = vec2f(textureDimensions(tmp));
      let tc = clamp(vec2i(floor(C / u.a.xy * td)), vec2i(0), vec2i(td) - 1);
      cand[n] = round(textureLoad(tmp, tc, 0).xy * u.c.w);
      n++;
    }
    if (hasNet) { cand[n] = netV; n++; }
    for (var i = 0; i < n; i++) {
      let c = J(cand[i]);
      if (c < bc) { bc = c; best = cand[i]; }
    }
    // Small refine around the winner.
    let rounds = i32(u.d.x);
    for (var r = 0; r < rounds; r++) {
      let center = best;
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          if (dx == 0 && dy == 0) { continue; }
          let v = center + vec2f(f32(dx), f32(dy));
          let c = J(v);
          if (c < bc) { bc = c; best = v; }
        }
      }
      if (all(best == center)) { break; }
    }
  }
  var sub = vec2f(0.0);
  if (u.c.z > 0.5) {
    sub.x = para(J(best - vec2f(1.0, 0.0)), bc, J(best + vec2f(1.0, 0.0)));
    sub.y = para(J(best - vec2f(0.0, 1.0)), bc, J(best + vec2f(0.0, 1.0)));
  }
  return vec4f(best + sub, sad(best), eA);
}
`;

  // ---------- vector median + consistency ----------
  const fb = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var F: texture_2d<f32>;   // this direction (raw)
@group(0) @binding(2) var G: texture_2d<f32>;   // the other direction (raw)
@group(0) @binding(3) var<uniform> u: U;        // a: level-0 size, flow size; b: hasNet, direction, occlusion scale (working px)
@group(0) @binding(4) var netOcc: texture_2d<f32>; // FlowNet occlusion logits (A, B)

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = vec2i(floor(pos.xy));
  let m = vec2i(u.a.zw) - 1;
  var cv: array<vec2f, 9>;
  var k = 0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      cv[k] = textureLoad(F, clamp(c + vec2i(i, j), vec2i(0), m), 0).xy;
      k++;
    }
  }
  // Vector median: the vector closest (L1) to all the others.
  var bi = 4;
  var bd = 1e9;
  for (var a = 0; a < 9; a++) {
    var d = 0.0;
    for (var b = 0; b < 9; b++) { let e = abs(cv[a] - cv[b]); d += e.x + e.y; }
    if (d < bd) { bd = d; bi = a; }
  }
  let v = cv[bi];
  let ctr = textureLoad(F, c, 0);
  let C = (vec2f(c) + 0.5) * 4.0;
  let g = textureSampleLevel(G, samp, (C + v) / (4.0 * u.a.zw), 0.0).xy;
  var occ = length(v + g);
  if (u.b.x > 0.5) {
    // The network's occlusion (this direction's frame hidden in the other).
    let l = textureSampleLevel(netOcc, samp, C / u.a.xy, 0.0).xy;
    occ = max(occ, u.b.z / (1.0 + exp(-select(l.x, l.y, u.b.y > 0.5))));
  }
  return vec4f(v, ctr.z, occ);
}
`;

  // ---------- frame-pair summary ----------
  const stat = (o) => header(o) + `
@group(0) @binding(0) var XA: texture_2d<f32>;  // coarsest luma level, A
@group(0) @binding(1) var XB: texture_2d<f32>;  // coarsest luma level, B
@group(0) @binding(2) var F: texture_2d<f32>;   // coarsest motion, A->B (z: cost, w: texture)
@group(0) @binding(3) var<uniform> u: U;        // b: conf lo, conf hi, cut ratio, cut dY

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let d = vec2i(textureDimensions(XA));
  var dz = 0.0; var ya = 0.0; var yb = 0.0;
  for (var y = 0; y < d.y; y++) {
    for (var x = 0; x < d.x; x++) {
      let a = textureLoad(XA, vec2i(x, y), 0).r;
      let b = textureLoad(XB, vec2i(x, y), 0).r;
      dz += abs(a - b); ya += a; yb += b;
    }
  }
  let n = f32(d.x * d.y);
  let fd = vec2i(textureDimensions(F));
  var cs = 0.0;
  var es = 0.0;
  for (var y = 0; y < fd.y; y++) {
    for (var x = 0; x < fd.x; x++) { let f = textureLoad(F, vec2i(x, y), 0); cs += f.z; es += f.w; }
  }
  // Best-match error relative to texture, over the whole frame (textured
  // areas count most; flat noisy ones can't fake a cut).
  let ratio = cs / (es + 0.0005 * f32(fd.x * fd.y));
  let conf = 1.0 - smoothstep(u.b.x, u.b.y, ratio);
  let dy = abs(ya - yb) / n;
  let cut = select(0.0, 1.0, ratio > u.b.z || (dy > u.b.w && ratio > u.b.x));
  let dup = select(0.0, 1.0, dz / n < 0.0015);
  return vec4f(conf, cut, dup, ratio);
}
`;

  // ---------- motion at time t (Balanced / Quality) ----------
  const tflow = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var LA: texture_2d<f32>;
@group(0) @binding(2) var LB: texture_2d<f32>;
@group(0) @binding(3) var F: texture_2d<f32>;   // A->B, median + consistency
@group(0) @binding(4) var B: texture_2d<f32>;   // B->A, median + consistency
@group(0) @binding(5) var<uniform> u: U;
// a: level-0 size, flow size; b: t, occ lo, occ hi, occ strength

var<private> C: vec2f;
var<private> t: f32;

fn fS(p: vec2f) -> vec4f { return textureSampleLevel(F, samp, p / (4.0 * u.a.zw), 0.0); }
fn bS(p: vec2f) -> vec4f { return textureSampleLevel(B, samp, p / (4.0 * u.a.zw), 0.0); }
fn la(p: vec2f) -> vec2f { return textureSampleLevel(LA, samp, p / u.a.xy, 0.0).rg; }
fn lb(p: vec2f) -> vec2f { return textureSampleLevel(LB, samp, p / u.a.xy, 0.0).rg; }

// Bilateral match of candidate v at time t: (cost, texture energy).
fn bil(v: vec2f) -> vec2f {
  var c = 0.0;
  var e = 0.0;
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let P = C + vec2f(f32(i * 2 - 3), f32(j * 2 - 3));
      let a = la(P - t * v);
      let b = lb(P + (1.0 - t) * v);
      c += abs(a.y - b.y) + 0.25 * abs(a.x - b.x);
      e += abs(a.y) + abs(b.y);
    }
  }
  return vec2f(c, e) / 16.0;
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  C = (floor(pos.xy) + 0.5) * 4.0;
  t = u.b.x;
  // Where is the content that passes through C at time t? Solve
  // p + t F(p) = C (from A) and q + (1-t) B(q) = C (from B) by iteration.
  var vF = fS(C).xy;
  for (var i = 0; i < 3; i++) { vF = fS(C - t * vF).xy; }
  var uB = bS(C).xy;
  for (var i = 0; i < 3; i++) { uB = bS(C - (1.0 - t) * uB).xy; }
  // No zero candidate here: on repeating patterns it can match as well as the
  // true motion. Still content is handled per pixel in warp.
  var cand = array<vec2f, 8>(vF, -uB, fS(C).xy, -bS(C).xy,
    fS(C + vec2f(4.0, 0.0)).xy, fS(C - vec2f(4.0, 0.0)).xy, fS(C + vec2f(0.0, 4.0)).xy, fS(C - vec2f(0.0, 4.0)).xy);
  let n = 8;
  var best = vF;
  var bc = vec2f(1e9, 1.0);
  for (var i = 0; i < n; i++) {
    let r = bil(cand[i]);
    if (r.x < bc.x) { bc = r; best = cand[i]; }
  }
  // Occlusion only moves weight between A and B: where A's pixel gets
  // covered, B there shows something else (and the other way round).
  let occA = smoothstep(u.b.y, u.b.z, fS(C - t * best).w);
  let occB = smoothstep(u.b.y, u.b.z, bS(C + (1.0 - t) * best).w);
  return vec4f(best, 1.0 - u.b.w * occB, 1.0 - u.b.w * occA);
}
`;

  // ---------- the displayed frame ----------
  const warp = (o) => header(o) + `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var HA: texture_2d<f32>;  // frame A, as rendered (output size)
@group(0) @binding(2) var HB: texture_2d<f32>;  // frame B
@group(0) @binding(3) var LA: texture_2d<f32>;  // working luma, A
@group(0) @binding(4) var LB: texture_2d<f32>;  // working luma, B
@group(0) @binding(5) var FL: texture_2d<f32>;  // tflow output (or raw A->B for Performance)
@group(0) @binding(6) var ST: texture_2d<f32>;  // pair summary
@group(0) @binding(7) var<uniform> u: U;
// a: out size, level-0 size; b: flow size, t, mode (0 interpolate, 1 show A, 2 show B)
// c: compare, -, -, -

fn la(p: vec2f) -> vec2f { return textureSampleLevel(LA, samp, p / u.a.zw, 0.0).rg; }
fn lb(p: vec2f) -> vec2f { return textureSampleLevel(LB, samp, p / u.a.zw, 0.0).rg; }
fn fl(p: vec2f) -> vec4f { return textureSampleLevel(FL, samp, p / (4.0 * u.b.xy), 0.0); }

fn bmatch(P: vec2f, v: vec2f, t: f32) -> f32 {
  let a = la(P - t * v);
  let b = lb(P + (1.0 - t) * v);
  return abs(a.x - b.x) + abs(a.y - b.y);
}

// Catmull-Rom, 5 bilinear taps (corners dropped): keeps warped frames sharp.
fn cr(T: texture_2d<f32>, uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(T));
  let sp = uv * size;
  let tc = floor(sp - 0.5) + 0.5;
  let f = sp - tc;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t0 = (tc - 1.0) / size;
  let t3 = (tc + 2.0) / size;
  let t12 = (tc + w2 / w12) / size;
  var r = textureSampleLevel(T, samp, vec2f(t12.x, t0.y), 0.0) * (w12.x * w0.y);
  r += textureSampleLevel(T, samp, vec2f(t0.x, t12.y), 0.0) * (w0.x * w12.y);
  r += textureSampleLevel(T, samp, t12, 0.0) * (w12.x * w12.y);
  r += textureSampleLevel(T, samp, vec2f(t3.x, t12.y), 0.0) * (w3.x * w12.y);
  r += textureSampleLevel(T, samp, vec2f(t12.x, t3.y), 0.0) * (w12.x * w3.y);
  let ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(r / ws, vec4f(0.0));
}

fn fetch(T: texture_2d<f32>, uv: vec2f) -> vec4f {
  if (TIER >= 2u) { return cr(T, uv); }
  return textureSampleLevel(T, samp, uv, 0.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let ip = vec2i(pos.xy);
  let mode = u32(u.b.w + 0.5);
  if (mode == 1u) { return textureLoad(HA, ip, 0); }
  if (mode == 2u) { return textureLoad(HB, ip, 0); }
  let t = u.b.z;
  let uv = pos.xy / u.a.xy;
  let P = uv * u.a.zw;
  let st = textureLoad(ST, vec2i(0), 0);
  let nearestA = t < 0.5;
  // Before / after: the left half shows the real frames only.
  if ((u.c.x > 0.5 && uv.x < 0.5) || st.y > 0.5) {
    if (nearestA) { return textureLoad(HA, ip, 0); }
    return textureLoad(HB, ip, 0);
  }

  var v: vec2f;
  var relA = 1.0;
  var relB = 1.0;
  if (TIER == 0u) {
    v = fl(P).xy;
    for (var i = 0; i < 2; i++) { v = fl(P - t * v).xy; }
  } else if (TIER == 1u) {
    let s = fl(P);
    v = s.xy; relA = s.z; relB = s.w;
  } else {
    // Joint upsampling: the 4 nearest cells, weighted by how well each
    // vector matches here (keeps motion edges on object edges).
    let q = P * 0.25 - 0.5;
    let b0 = floor(q);
    let f = q - b0;
    let mx = vec2i(u.b.xy) - 1;
    var acc = vec4f(0.0);
    var ws = 0.0;
    for (var j = 0; j < 2; j++) {
      for (var i = 0; i < 2; i++) {
        let s = textureLoad(FL, clamp(vec2i(b0) + vec2i(i, j), vec2i(0), mx), 0);
        let wb = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
        let w = wb * exp(-60.0 * bmatch(P, s.xy, t)) + 1e-5;
        acc += s * w;
        ws += w;
      }
    }
    acc /= ws;
    v = acc.xy; relA = acc.z; relB = acc.w;
  }
  if (st.z > 0.5) { v = vec2f(0.0); }  // duplicate frame

  let sc = 1.0 / u.a.zw;
  let pa = uv - t * v * sc;
  let pb = uv + (1.0 - t) * v * sc;
  if (any(pa < vec2f(0.0)) || any(pa > vec2f(1.0))) { relA = 0.0; }
  if (any(pb < vec2f(0.0)) || any(pb > vec2f(1.0))) { relB = 0.0; }
  let wa = (1.0 - t) * relA;
  let wb = t * relB;
  // Whole-pair confidence (near-cuts, chaos): toward the nearest real frame.
  let k = st.x;
  var nr = vec4f(0.0);
  if (k < 1.0 || wa + wb < 1e-3) {
    if (nearestA) { nr = textureLoad(HA, ip, 0); } else { nr = textureLoad(HB, ip, 0); }
    if (wa + wb < 1e-3 || k <= 0.0) { return nr; }
  }
  var col = vec4f(0.0);
  if (wa > 0.0) { col += fetch(HA, pa) * wa; }
  if (wb > 0.0) { col += fetch(HB, pb) * wb; }
  col /= wa + wb;
  if (k < 1.0) { return vec4f(mix(nr.rgb, col.rgb, k), 1.0); }
  return vec4f(col.rgb, 1.0);
}
`;

  VU.FLOW = { lum0, lumDown, me, fb, stat, tflow, warp };
})();
