// WGSL for the neural frame-generation motion: LiveGameEnhancer's FlowNet
// (training/framegen/flownet.py) as compute passes. src/gpu/flownet.js wires
// them up; test/flownet.html checks them against PyTorch
// (test/fixtures/flownet, made by tools/make_flownet_fixture.py).
//
// Network (all 3x3 pad 1; input = 512x288 frame - 0.5; both frames share the encoder):
//   encoder  3->16 s2, 16->16 | 16->32 s2, 32->32 | 32->48 s2, 48->48 | 48->64 s2, 64->64
//            -> f2 (32 x 128x72), f3 (48 x 64x36), f4 (64 x 32x18), ReLU everywhere
//   1/16  x = d4(cat[corr(a4,b4,r4), a4, b4]);              flow4 = h4(x)
//   1/8   x = d3(cat[up2(x), 2 up2(flow4), corr(a3,b3,r3), a3, b3]); flow3 = 2 up2(flow4) + h3(x)
//   1/4   x = d2(cat[up2(x), 2 up2(flow3), corr(a2,b2,r2), a2, b2]); o = h2(x)
//   out   flow = 4 (2 up2(flow3) + o[0:4]) (512-px units), occlusion logits o[4:6]
// corr: per-pixel features normalised by sqrt(mean_c f^2 + 1e-4), mean over
// channels of a * shifted b, (2r+1)^2 shifts (dy outer), zeros outside.
// Activations are planar f32 (channel, y, x); src/gpu/flownet.js lays the
// weights out so each thread reads 4 output channels as one vec4.
(() => {
  const VU = (globalThis.__VU ||= {});
  const SPEC = Object.freeze({ IW: 512, IH: 288, OW: 128, OH: 72 });
  const u = (n) => `${n | 0}u`;

  // Area average of the frame (texture_2d, sRGB-encoded values) to 512x288
  // over pixel ranges [floor(i*in/out), ceil((i+1)*in/out)), then 8-bit (as
  // the app's IOSurface input), minus 0.5. Planar out. One thread per pixel:
  // even from 4K each covers only ~8x8 source pixels.
  const thumb = () => `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(SPEC.IW)} || id.y >= ${u(SPEC.IH)}) { return; }
  let sz = textureDimensions(src);
  let x0 = (id.x * sz.x) / ${u(SPEC.IW)};
  let x1 = ((id.x + 1u) * sz.x + ${u(SPEC.IW - 1)}) / ${u(SPEC.IW)};
  let y0 = (id.y * sz.y) / ${u(SPEC.IH)};
  let y1 = ((id.y + 1u) * sz.y + ${u(SPEC.IH - 1)}) / ${u(SPEC.IH)};
  var acc = vec3f(0.0);
  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) { acc += textureLoad(src, vec2u(x, y), 0).rgb; }
  }
  let q = round(clamp(acc / f32((x1 - x0) * (y1 - y0)), vec3f(0.0), vec3f(1.0)) * 255.0) / 255.0 - 0.5;
  let o = id.y * ${u(SPEC.IW)} + id.x;
  dst[o] = q.r;
  dst[o + ${u(SPEC.IW * SPEC.IH)}] = q.g;
  dst[o + ${u(2 * SPEC.IW * SPEC.IH)}] = q.b;
}`;

  // One 3x3 conv layer. L: { cin, cout, coutP (multiple of 4*ob), stride,
  // relu, iw, ih, ow, oh, wv, bv (vec4 offsets), srcs: [channel counts,
  // summing to cin] (the concatenation, one buffer each), add (a residual with
  // cout channels added after the bias), px, ob, ks }.
  // A thread computes px neighbouring output pixels x ob groups of 4 output
  // channels (each input it loads is used ob times, each weight px times),
  // over every ks-th input channel; the workgroup's ks slices are summed in
  // shared memory. Splitting the input channels keeps the GPU busy on the
  // small, deep layers, where one thread per output would be a long serial
  // chain with too few threads to hide memory latency.
  const conv = (L) => {
    const n = L.srcs.length, PX = L.px, OB = L.ob, KS = L.ks, s = L.stride, NA = PX * OB;
    const binds = L.srcs.map((_, i) => `@group(0) @binding(${1 + i}) var<storage, read> s${i}: array<f32>;`).join('\n');
    const R = (f) => Array.from({ length: PX }, (_, p) => f(p)).join('\n');
    const RB = (f) => Array.from({ length: OB }, (_, b) => f(b)).join('\n');
    const RPB = (f) => Array.from({ length: NA }, (_, i) => f(Math.floor(i / OB), i % OB, i)).join('\n');
    let loops = '', base = 0;
    L.srcs.forEach((ch, i) => {
      loops += `
    for (var ic = k; ic < ${u(ch)}; ic += ${u(KS)}) {
      let plane = ic * ${u(L.ih * L.iw)};
      for (var ky = 0u; ky < 3u; ky++) {
        let iy = i32(oy * ${u(s)} + ky) - 1;
        if (iy < 0 || iy >= ${L.ih | 0}) { continue; }
        let row = plane + u32(iy) * ${u(L.iw)};
        for (var kx = 0u; kx < 3u; kx++) {
          let wi = ${u(L.wv)} + ((${u(base)} + ic) * 9u + ky * 3u + kx) * ${u(L.coutP / 4)} + g;
${RB((b) => `          let w${b} = W[wi + ${b}u];`)}
${R((p) => `          let ix${p} = i32((x0 + ${p}u) * ${u(s)} + kx) - 1;
          let v${p} = select(0.0, s${i}[row + u32(clamp(ix${p}, 0, ${L.iw - 1}))], ix${p} >= 0 && ix${p} < ${L.iw | 0});`)}
${RPB((p, b) => `          a${p}_${b} += w${b} * v${p};`)}
        }
      }
    }`;
      base += ch;
    });
    const plane = L.ow * L.oh;
    const NP = 64 / KS;
    return `
@group(0) @binding(0) var<storage, read> W: array<vec4f>;
${binds}
@group(0) @binding(${1 + n}) var<storage, read_write> dst: array<f32>;
${L.add ? `@group(0) @binding(${2 + n}) var<storage, read> addv: array<f32>;` : ''}
${KS > 1 ? `var<workgroup> red: array<vec4f, ${64 * NA}>;` : ''}
@compute @workgroup_size(8, ${8 / KS}, ${KS})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u,
        @builtin(workgroup_id) wid: vec3u) {
  let x0 = gid.x * ${u(PX)};
  let oy = gid.y;
  let k = lid.z;
  let g = wid.z * ${u(OB)};
  let valid = x0 < ${u(L.ow)} && oy < ${u(L.oh)};
  let first = k == 0u;
${RB((b) => `  let bias${b} = select(vec4f(0.0), W[${u(L.bv)} + g + ${b}u], first);`)}
${RPB((p, b) => `  var a${p}_${b} = bias${b};`)}
  if (valid) {${loops}
  }
${KS > 1 ? `  let slot = lid.y * 8u + lid.x;
${RPB((p, b, i) => `  red[(k * ${u(NP)} + slot) * ${u(NA)} + ${i}u] = a${p}_${b};`)}
  workgroupBarrier();
  if (first) {
    for (var kk = 1u; kk < ${u(KS)}; kk++) {
      let o = (kk * ${u(NP)} + slot) * ${u(NA)};
${RPB((p, b, i) => `      a${p}_${b} += red[o + ${i}u];`)}
    }
  }` : ''}
  if (!(valid && first)) { return; }
${RPB((p, b) => `  {
    let ox = x0 + ${p}u;
    if (ox < ${u(L.ow)}) {
      var r = a${p}_${b};
      ${L.relu ? 'r = max(r, vec4f(0.0));' : ''}
      for (var j = 0u; j < 4u; j++) {
        let oc = (g + ${b}u) * 4u + j;
        if (oc < ${u(L.cout)}) {
          let o = oc * ${u(plane)} + oy * ${u(L.ow)} + ox;
          ${L.add ? 'dst[o] = r[j] + addv[o];' : 'dst[o] = r[j];'}
        }
      }
    }
  }`)}
}`;
  };

  // 1 / sqrt(mean_c f^2 + 1e-4) per pixel (the cost volume's normalisation).
  const norm = (C, w, h) => `
@group(0) @binding(0) var<storage, read> f: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(w)} || id.y >= ${u(h)}) { return; }
  let p = id.y * ${u(w)} + id.x;
  var s = 0.0;
  for (var c = 0u; c < ${u(C)}; c++) { let v = f[c * ${u(w * h)} + p]; s += v * v; }
  dst[p] = inverseSqrt(s / ${C}.0 + 1e-4);
}`;

  // Cost volume: out[(dy*(2r+1)+dx)] = mean_c (a * ia) (b(+d) * ib(+d)).
  // One thread per pixel and dy (dispatch z = 2r+1), all dx at once, so each
  // feature of a is loaded once per row of shifts.
  const corr = (C, w, h, r) => {
    const D = 2 * r + 1;
    const RD = (f) => Array.from({ length: D }, (_, i) => f(i, i - r)).join('\n');
    return `
@group(0) @binding(0) var<storage, read> fa: array<f32>;
@group(0) @binding(1) var<storage, read> fb: array<f32>;
@group(0) @binding(2) var<storage, read> na: array<f32>;
@group(0) @binding(3) var<storage, read> nb: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(w)} || id.y >= ${u(h)}) { return; }
  let P = ${u(w * h)};
  let p = id.y * ${u(w)} + id.x;
  let y = i32(id.y) + i32(id.z) - ${r};
  let rowOk = y >= 0 && y < ${h};
  let row = u32(clamp(y, 0, ${h - 1})) * ${u(w)};
${RD((i, d) => `  let x${i} = i32(id.x) + (${d});
  let ok${i} = rowOk && x${i} >= 0 && x${i} < ${w};
  let q${i} = row + u32(clamp(x${i}, 0, ${w - 1}));
  var s${i} = 0.0;`)}
  if (rowOk) {
    for (var c = 0u; c < ${u(C)}; c++) {
      let va = fa[c * P + p];
      let cb = c * P;
${RD((i) => `      s${i} += va * fb[cb + q${i}];`)}
    }
  }
  let ia = na[p] / ${C}.0;
${RD((i) => `  dst[(id.z * ${u(D)} + ${i}u) * P + p] = select(0.0, s${i} * ia * nb[q${i}], ok${i});`)}
}`;
  };

  // Bilinear x2 (PyTorch, align_corners=False), times scale. C x h x w -> C x 2h x 2w.
  const up2 = (C, w, h, scale) => `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(2 * w)} || id.y >= ${u(2 * h)}) { return; }
  let sx = max((f32(id.x) + 0.5) * 0.5 - 0.5, 0.0);
  let sy = max((f32(id.y) + 0.5) * 0.5 - 0.5, 0.0);
  let x0 = u32(sx); let y0 = u32(sy);
  let x1 = min(x0 + 1u, ${u(w - 1)}); let y1 = min(y0 + 1u, ${u(h - 1)});
  let lx = sx - f32(x0); let ly = sy - f32(y0);
  for (var c = 0u; c < ${u(C)}; c++) {
    let b = c * ${u(w * h)};
    let v = mix(mix(src[b + y0 * ${u(w)} + x0], src[b + y0 * ${u(w)} + x1], lx),
                mix(src[b + y1 * ${u(w)} + x0], src[b + y1 * ${u(w)} + x1], lx), ly);
    dst[c * ${u(4 * w * h)} + id.y * ${u(2 * w)} + id.x] = v * ${scale.toFixed(1)};
  }
}`;

  // Final: flow = 4 (u + o[0:4]) -> rgba16float, occlusion logits o[4:6] -> rg of the second texture.
  const out = () => `
@group(0) @binding(0) var<storage, read> o: array<f32>;
@group(0) @binding(1) var<storage, read> uf: array<f32>;
@group(0) @binding(2) var flowT: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var occT: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${u(SPEC.OW)} || id.y >= ${u(SPEC.OH)}) { return; }
  let P = ${u(SPEC.OW * SPEC.OH)};
  let p = id.y * ${u(SPEC.OW)} + id.x;
  let f = vec4f(o[p] + uf[p], o[P + p] + uf[P + p], o[2u * P + p] + uf[2u * P + p], o[3u * P + p] + uf[3u * P + p]) * 4.0;
  textureStore(flowT, id.xy, f);
  textureStore(occT, id.xy, vec4f(o[4u * P + p], o[5u * P + p], 0.0, 0.0));
}`;

  VU.FLOWNET = { SPEC, thumb, conv, norm, corr, up2, out };
})();
