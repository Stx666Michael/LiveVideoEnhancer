// WGSL for the neural HDR engine: LiveGameEnhancer's grid network (GridNet,
// HDRNet-style) as compute passes, plus the slicing/apply functions the final
// pass uses. The maths mirrors LiveGameEnhancer's training/model.py and
// Shaders.swift exactly (thumbnail, guide, grid layout, trilinear weights,
// residual affine, range compression, soft clip); test/itm.html checks it
// against PyTorch (test/fixtures/itm, made by tools/make_itm_fixture.py).
//
// Network (all 3x3 pad 1 unless noted; input = thumbnail - 0.5):
//   down   3->16 s2, 16->32 s2, 32->64 s2, 64->64 s2 (ReLU each)  -> 64 x 9x16
//   local  64->64 ReLU, 64->64
//   global 64->64 s2 ReLU (5x8), 64->64 s2 ReLU (3x4), mean, 1x1 ReLU, 1x1
//   head   1x1 64->96 on relu(local + global)   -> grid (96, 9, 16), channel c*8 + z
// Activations are planar f32 (channel, y, x); weights are re-laid out by
// src/gpu/itm.js so each thread reads 4 output channels as one vec4.
(() => {
  const VU = (globalThis.__VU ||= {});

  const SPEC = Object.freeze({ GW: 16, GH: 9, GD: 8, NC: 12, TW: 256, TH: 144, PMAX: 8.0 });
  const { GW, GH, GD, NC, TW, TH } = SPEC;
  const u = (n) => `${n | 0}u`;

  // Area average of the frame (sRGB-encoded values) to 256x144, pixel ranges
  // [floor(i*in/out), ceil((i+1)*in/out)), then 8-bit, then minus 0.5.
  // One workgroup per thumbnail pixel: its 64 threads read neighbouring video
  // pixels (coalesced) and sum in shared memory; one thread per pixel walking
  // its whole area was 5x slower on 4K video.
  // src: 'ext' (the video, texture_external) or 'tex' (texture_2d, tests).
  const thumb = (src) => `
@group(0) @binding(0) var src: ${src === 'ext' ? 'texture_external' : 'texture_2d<f32>'};
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
fn ld(p: vec2u) -> vec3f { return ${src === 'ext' ? 'textureLoad(src, p)' : 'textureLoad(src, p, 0)'}.rgb; }
var<workgroup> part: array<vec3f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let sz = textureDimensions(src);
  let x0 = (wg.x * sz.x) / ${u(TW)};
  let x1 = ((wg.x + 1u) * sz.x + ${u(TW - 1)}) / ${u(TW)};
  let y0 = (wg.y * sz.y) / ${u(TH)};
  let y1 = ((wg.y + 1u) * sz.y + ${u(TH - 1)}) / ${u(TH)};
  let rw = x1 - x0;
  let n = rw * (y1 - y0);
  var acc = vec3f(0.0);
  for (var k = t; k < n; k += 64u) { acc += ld(vec2u(x0 + k % rw, y0 + k / rw)); }
  part[t] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (t < s) { part[t] += part[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let q = round(clamp(part[0] / f32(n), vec3f(0.0), vec3f(1.0)) * 255.0) / 255.0 - 0.5;
    let o = wg.y * ${u(TW)} + wg.x;
    dst[o] = q.r;
    dst[o + ${u(TW * TH)}] = q.g;
    dst[o + ${u(2 * TW * TH)}] = q.b;
  }
}`;

  // One conv layer. L: { cin, cout, k, stride, pad, relu, iw, ih, ow, oh,
  // wv, bv (offsets in vec4 units) }. Thread = one output pixel x 4 output
  // channels. head: input is relu(src + vec[c]) (local + global).
  const conv = (L, head = false) => `
@group(0) @binding(0) var<storage, read> W: array<vec4f>;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
${head ? '@group(0) @binding(3) var<storage, read> addv: array<f32>;' : ''}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(L.ow)} || id.y >= ${u(L.oh)}) { return; }
  let o4 = id.z;
  var acc = W[${u(L.bv)} + o4];
  for (var ic = 0u; ic < ${u(L.cin)}; ic++) {
    ${head ? 'let av = addv[ic];' : ''}
    for (var ky = 0u; ky < ${u(L.k)}; ky++) {
      let iy = i32(id.y * ${u(L.stride)} + ky) - ${L.pad | 0};
      if (iy < 0 || iy >= ${L.ih | 0}) { continue; }
      for (var kx = 0u; kx < ${u(L.k)}; kx++) {
        let ix = i32(id.x * ${u(L.stride)} + kx) - ${L.pad | 0};
        if (ix < 0 || ix >= ${L.iw | 0}) { continue; }
        var v = src[(ic * ${u(L.ih)} + u32(iy)) * ${u(L.iw)} + u32(ix)];
        ${head ? 'v = max(v + av, 0.0);' : ''}
        acc += W[${u(L.wv)} + ((ic * ${u(L.k)} + ky) * ${u(L.k)} + kx) * ${u(L.cout / 4)} + o4] * v;
      }
    }
  }
  ${L.relu ? 'acc = max(acc, vec4f(0.0));' : ''}
  let plane = ${u(L.oh * L.ow)};
  let o = id.y * ${u(L.ow)} + id.x + o4 * 4u * plane;
  dst[o] = acc.x;
  dst[o + plane] = acc.y;
  dst[o + 2u * plane] = acc.z;
  dst[o + 3u * plane] = acc.w;
}`;

  // Global branch: mean over H,W of each channel.
  const mean = (c, n) => `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(c)}) { return; }
  var s = 0.0;
  for (var i = 0u; i < ${u(n)}; i++) { s += src[id.x * ${u(n)} + i]; }
  dst[id.x] = s / ${n.toFixed(1)};
}`;

  // Temporal smoothing (LiveGameEnhancer's GridStore): exponential, tau seconds; a
  // big change (mean |new - old| over every 7th value > 0.25, a scene cut) or
  // a reset replaces the grid at once. Keeps the smoothed grid in GPU layout
  // ((z*GH + y)*GW + x)*NC + c and writes it to the 3D texture the final pass
  // reads, GW x GH x 3*GD: texel (x, y, row*GD + z) = that row of the 3x4
  // affine, so each row is its own slab and filtering never mixes rows.
  // fmt: the texture's format (rgba32float where filterable, else rgba16float).
  const N = GW * GH * GD * NC;
  const smooth = (fmt) => `
struct SU { dt: f32, tau: f32, reset: f32, pad: f32 };
@group(0) @binding(0) var<storage, read> gnew: array<f32>;
@group(0) @binding(1) var<storage, read_write> acc: array<f32>;
@group(0) @binding(2) var gridT: texture_storage_3d<${fmt}, write>;
@group(0) @binding(3) var<uniform> su: SU;
var<workgroup> part: array<f32, 256>;
fn netIdx(i: u32) -> u32 {
  let c = i % ${u(NC)};
  let cell = i / ${u(NC)};
  let x = cell % ${u(GW)};
  let y = (cell / ${u(GW)}) % ${u(GH)};
  let z = cell / ${u(GW * GH)};
  return ((c * ${u(GD)} + z) * ${u(GH)} + y) * ${u(GW)} + x;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var s = 0.0;
  for (var i = t * 7u; i < ${u(N)}; i += ${u(256 * 7)}) { s += abs(gnew[netIdx(i)] - acc[i]); }
  part[t] = s;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k = k >> 1u) {
    if (t < k) { part[t] += part[t + k]; }
    workgroupBarrier();
  }
  let diff = part[0] / ${(Math.floor(N / 7)).toFixed(1)};
  let a = select(1.0 - exp(-su.dt / su.tau), 1.0, su.reset > 0.5 || diff > 0.25);
  storageBarrier();
  for (var tx = t; tx < ${u(GW * GH * GD * 3)}; tx += 256u) {
    let cell = tx / 3u;
    let r = tx % 3u;
    var v = vec4f(0.0);
    for (var j = 0u; j < 4u; j++) {
      let i = cell * ${u(NC)} + r * 4u + j;
      let n = acc[i] + (gnew[netIdx(i)] - acc[i]) * a;
      acc[i] = n;
      v[j] = n;
    }
    textureStore(gridT, vec3u(cell % ${u(GW)}, (cell / ${u(GW)}) % ${u(GH)}, r * ${u(GD)} + cell / ${u(GW * GH)}), v);
  }
}`;

  // Slicing + apply + range mapping. Needs: gridT (texture_3d<f32>), LUMW, toLin,
  // and for filter mode a linear clamp sampler named samp.
  // mode 'filter': three hardware trilinear samples (one per affine row): the
  // texture unit does the 8-corner blend. 'exact': 24 loads, blended in f32
  // like LiveGameEnhancer's Metal sliceGrid; 3x slower at 4K, kept for tests.
  const sliceFns = (mode = 'filter') => `
const ITM_PMAX = ${SPEC.PMAX.toFixed(1)};
// Guide: half luma, half max channel, on the sRGB-encoded value.
fn itmGuide(s: vec3f) -> f32 {
  return clamp(0.5 * (dot(s, LUMW) + max(s.r, max(s.g, s.b))), 0.0, 1.0);
}
// Trilinear grid lookup (border clamp) and the residual 3x4 affine in linear
// light. srgb: encoded colour, uv: position in the visible video (0..1).
// Returns linear light, 1 = SDR white, 0..ITM_PMAX.
fn itmApply(srgb: vec3f, uv: vec2f) -> vec3f {
  let gp = vec3f(clamp(uv.x * ${GW.toFixed(1)} - 0.5, 0.0, ${(GW - 1).toFixed(1)}),
                 clamp(uv.y * ${GH.toFixed(1)} - 0.5, 0.0, ${(GH - 1).toFixed(1)}),
                 clamp(itmGuide(srgb) * ${GD.toFixed(1)} - 0.5, 0.0, ${(GD - 1).toFixed(1)}));
${mode === 'filter' ? `
  // Texel centres: (i + 0.5) / n; row r's slab starts at z = r * GD.
  let tc = (gp + 0.5) / vec3f(${GW.toFixed(1)}, ${GH.toFixed(1)}, ${(3 * GD).toFixed(1)});
  let dz = 1.0 / 3.0;
  let r0 = textureSampleLevel(gridT, samp, tc, 0.0);
  let r1 = textureSampleLevel(gridT, samp, tc + vec3f(0.0, 0.0, dz), 0.0);
  let r2 = textureSampleLevel(gridT, samp, tc + vec3f(0.0, 0.0, 2.0 * dz), 0.0);` : `
  let b0 = vec3i(floor(gp));
  let f = gp - vec3f(b0);
  let b1 = min(b0 + vec3i(1), vec3i(${GW - 1}, ${GH - 1}, ${GD - 1}));
  var r0 = vec4f(0.0);
  var r1 = vec4f(0.0);
  var r2 = vec4f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let hx = (k & 1u) != 0u;
    let hy = (k & 2u) != 0u;
    let hz = (k & 4u) != 0u;
    let q = vec3i(select(b0.x, b1.x, hx), select(b0.y, b1.y, hy), select(b0.z, b1.z, hz));
    let w = select(1.0 - f.x, f.x, hx) * select(1.0 - f.y, f.y, hy) * select(1.0 - f.z, f.z, hz);
    r0 += w * textureLoad(gridT, q, 0);
    r1 += w * textureLoad(gridT, q + vec3i(0, 0, ${GD}), 0);
    r2 += w * textureLoad(gridT, q + vec3i(0, 0, ${2 * GD}), 0);
  }`}
  let lin = toLin(srgb);
  let x = vec4f(lin, 1.0);
  return max(lin + vec3f(dot(r0, x), dot(r1, x), dot(r2, x)), vec3f(0.0));
}
fn itmMaxc(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
// 0..ITM_PMAX -> 0..pk: compress only the part above SDR white.
fn itmCompress(c: vec3f, pk: f32) -> vec3f {
  let m = itmMaxc(c);
  if (m <= 1.0) { return c; }
  return c * ((1.0 + (m - 1.0) * (max(pk, 1.0) - 1.0) / (ITM_PMAX - 1.0)) / m);
}
// Hue-preserving soft roll-off of the max channel into [0, pk].
fn itmSoftClip(c: vec3f, pk: f32) -> vec3f {
  if (pk <= 1.0001) { return min(c, vec3f(1.0)); }
  let m = itmMaxc(c);
  let k = 0.8 * pk;
  if (m <= k) { return c; }
  return c * ((k + (pk - k) * tanh((m - k) / (pk - k))) / m);
}
`;

  // Final-pass function (src/shaders/wgsl.js, NEURAL variant). Needs the
  // classic finalFns (skinMask, Oklab, P3M) and P (Params).
  // P.pad2 = strength (0 = the SDR picture, 1 = the network's).
  const finalFns = `
@group(0) @binding(9) var gridT: texture_3d<f32>;
${sliceFns('filter')}
fn neuralExpand(g: vec3f, uv: vec2f) -> vec3f {
  let lin = toLin(g);
  let pk = max(1.0, min(P.peak, P.headroom));
  let hdr = itmSoftClip(itmCompress(itmApply(g, uv), pk), pk);
  let c = mix(lin, hdr, P.pad2);
  // The extension's own colour controls, as in the classic engine: chroma
  // boost in Oklab (skin excluded), vivid colours toward the P3 edge.
  let skin = skinMask(g);
  var lab = toOklab(c);
  lab = vec3f(lab.x, lab.yz * (1.0 + P.boost * (1.0 - 0.9 * skin)));
  let c2 = max(fromOklab(lab), vec3f(0.0));
  let mx = maxc(g);
  let vivid = (mx - min(g.r, min(g.g, g.b))) / max(mx, 1e-4);
  let stretch = P.wide * smoothstep(0.3, 0.8, vivid) * (1.0 - skin);
  let p3 = max(mix(P3M * c2, c2, stretch), vec3f(0.0));
  return p3 * min(1.0, pk / max(maxc(p3), 1e-4));
}
`;

  // Grid texture format: filterable f32 where the device allows it.
  // VU.itmGridFormat: test override.
  const gridFormat = (device) => VU.itmGridFormat || (device.features.has('float32-filterable') ? 'rgba32float' : 'rgba16float');

  VU.ITM = { SPEC, thumb, conv, mean, smooth, sliceFns, finalFns, gridFormat };
})();
