// GLSL ES 3.00 ports of the WGSL passes, for the WebGL2 fallback backend.
// Same algorithms and uniform layout (uP[4] mirrors the 64-byte WGSL Params).
// Data textures are stored top-row-first; only the final pass (to the screen)
// flips Y.
(() => {
  const VU = (globalThis.__VU ||= {});

  const VS = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  const header = (o) => `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#define TIER ${o.tier | 0}
uniform vec4 uP[4];
uniform sampler2D uT0;
uniform sampler2D uT1;
uniform sampler2D uT2;
out vec4 oColor;
#define SRC (uP[0].xy)
#define OUTSZ (uP[0].zw)
#define SHARP (uP[1].x)
#define TONE (uP[1].y)
#define PEAK (uP[1].z)
#define STRENGTH (uP[1].w)
#define COMPARE (uP[2].x)
#define LUMSZ (uP[3].xy)
const vec3 LUMW = vec3(0.2126, 0.7152, 0.0722);
float luma(vec3 c) { return dot(c, LUMW); }
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
`;

  const pre = (o) => header(o) + `
vec3 ld(ivec2 p) { return texelFetch(uT0, clamp(p, ivec2(0), ivec2(SRC) - 1), 0).rgb; }
void main() {
  vec2 pos = gl_FragCoord.xy;
  ivec2 ip = ivec2(pos);
  vec3 c = ld(ip);
#if TIER >= 2
  float cl = luma(c);
  vec3 acc = c;
  float wsum = 1.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      if (x == 0 && y == 0) continue;
      vec3 n = ld(ip + ivec2(x, y));
      float d = luma(n) - cl;
      float w = exp(-d * d * 400.0) * ((x != 0 && y != 0) ? 0.5 : 0.7);
      acc += n * w;
      wsum += w;
    }
  }
  c = mix(c, acc / wsum, TIER == 3 ? 0.75 : 0.5);
  float a = hash12(pos) * 6.2831853;
  float r = (TIER == 3 ? 8.0 : 5.0) * (0.5 + 0.5 * hash12(pos.yx + 17.0));
  ivec2 o1 = ivec2(round(vec2(cos(a), sin(a)) * r));
  ivec2 o2 = ivec2(-o1.y, o1.x);
  vec3 s1 = ld(ip + o1); vec3 s2 = ld(ip - o1);
  vec3 s3 = ld(ip + o2); vec3 s4 = ld(ip - o2);
  vec3 avg = (s1 + s2 + s3 + s4) * 0.25;
  vec3 dm = max(max(abs(s1 - c), abs(s2 - c)), max(abs(s3 - c), abs(s4 - c)));
  float diff = max(dm.r, max(dm.g, dm.b));
  float th = TIER == 3 ? 0.018 : 0.010;
  c = mix(c, avg, 1.0 - smoothstep(th * 0.5, th, diff));
#endif
  oColor = vec4(c, luma(c));
}
`;

  const lum = (o) => header(o) + `
void main() {
  vec2 center = floor(gl_FragCoord.xy) * 8.0 + 4.0;
  float acc = 0.0;
  for (int y = 0; y < 4; y++) {
    for (int x = 0; x < 4; x++) {
      vec2 off = vec2(float(x) * 2.0 - 3.0, float(y) * 2.0 - 3.0);
      float a = textureLod(uT0, (center + off) / SRC, 0.0).a;
      acc += log2(pow(max(a, 1e-6), 2.2) + 1e-4);
    }
  }
  oColor = vec4(acc / 16.0, 0.0, 0.0, 1.0);
}
`;

  const up = (o) => header(o) + `
vec4 L(ivec2 p) { return texelFetch(uT0, clamp(p, ivec2(0), ivec2(SRC) - 1), 0); }
void setF(inout vec2 dir, inout float len, float w, float lA, float lB, float lC, float lD, float lE) {
  float dirX = lD - lB;
  float dirY = lE - lA;
  float rX = 1.0 / max(max(abs(lD - lC), abs(lC - lB)), 0.001);
  float rY = 1.0 / max(max(abs(lE - lC), abs(lC - lA)), 0.001);
  float lx = clamp(abs(dirX) * rX, 0.0, 1.0);
  float ly = clamp(abs(dirY) * rY, 0.0, 1.0);
  lx *= lx; ly *= ly;
  dir += vec2(dirX, dirY) * w;
  len += (lx + ly) * w;
}
float easuW(vec2 off, vec2 dir, vec2 len2, float lob, float clp) {
  vec2 v = vec2(off.x * dir.x + off.y * dir.y, off.x * (-dir.y) + off.y * dir.x) * len2;
  float d2 = min(dot(v, v), clp);
  float wB = 0.4 * d2 - 1.0;
  float wA = lob * d2 - 1.0;
  wB *= wB; wA *= wA;
  wB = 1.5625 * wB - 0.5625;
  return wB * wA;
}
void main() {
  vec2 pos = gl_FragCoord.xy;
  vec2 pp0 = pos * (SRC / OUTSZ) - 0.5;
  vec2 fp = floor(pp0);
  ivec2 i = ivec2(fp);
  vec2 pp = pp0 - fp;
  vec4 sb = L(i + ivec2(0, -1)); vec4 sc = L(i + ivec2(1, -1));
  vec4 se = L(i + ivec2(-1, 0)); vec4 sf = L(i);
  vec4 sg = L(i + ivec2(1, 0));  vec4 sh = L(i + ivec2(2, 0));
  vec4 si = L(i + ivec2(-1, 1)); vec4 sj = L(i + ivec2(0, 1));
  vec4 sk = L(i + ivec2(1, 1));  vec4 sl = L(i + ivec2(2, 1));
  vec4 sn = L(i + ivec2(0, 2));  vec4 so = L(i + ivec2(1, 2));
  vec2 dir = vec2(0.0);
  float len = 0.0;
  float ox = 1.0 - pp.x, oy = 1.0 - pp.y;
  setF(dir, len, ox * oy,     sb.a, se.a, sf.a, sg.a, sj.a);
  setF(dir, len, pp.x * oy,   sc.a, sf.a, sg.a, sh.a, sk.a);
  setF(dir, len, ox * pp.y,   sf.a, si.a, sj.a, sk.a, sn.a);
  setF(dir, len, pp.x * pp.y, sg.a, sj.a, sk.a, sl.a, so.a);
  float dirR = dot(dir, dir);
  bool zro = dirR < (1.0 / 32768.0);
  dirR = zro ? 1.0 : inversesqrt(dirR);
  dir.x = zro ? 1.0 : dir.x;
  dir *= dirR;
  len *= 0.5;
#if TIER == 3
  len = min(len * 1.5, 1.0);
#endif
  len *= len;
  float stretch = dot(dir, dir) / max(max(abs(dir.x), abs(dir.y)), 0.001);
  vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  float lob = 0.5 + (0.21 - 0.5) * len;
  float clp = 1.0 / lob;
  float wb = easuW(vec2(0.0, -1.0) - pp, dir, len2, lob, clp);
  float wc = easuW(vec2(1.0, -1.0) - pp, dir, len2, lob, clp);
  float we = easuW(vec2(-1.0, 0.0) - pp, dir, len2, lob, clp);
  float wf = easuW(vec2(0.0, 0.0) - pp, dir, len2, lob, clp);
  float wg = easuW(vec2(1.0, 0.0) - pp, dir, len2, lob, clp);
  float wh = easuW(vec2(2.0, 0.0) - pp, dir, len2, lob, clp);
  float wi = easuW(vec2(-1.0, 1.0) - pp, dir, len2, lob, clp);
  float wj = easuW(vec2(0.0, 1.0) - pp, dir, len2, lob, clp);
  float wk = easuW(vec2(1.0, 1.0) - pp, dir, len2, lob, clp);
  float wl = easuW(vec2(2.0, 1.0) - pp, dir, len2, lob, clp);
  float wn = easuW(vec2(0.0, 2.0) - pp, dir, len2, lob, clp);
  float wo = easuW(vec2(1.0, 2.0) - pp, dir, len2, lob, clp);
  float wsum = wb + wc + we + wf + wg + wh + wi + wj + wk + wl + wn + wo;
#if TIER == 1
  float ly = (sb.a * wb + sc.a * wc + se.a * we + sf.a * wf + sg.a * wg + sh.a * wh +
              si.a * wi + sj.a * wj + sk.a * wk + sl.a * wl + sn.a * wn + so.a * wo) / wsum;
  ly = clamp(ly, min(min(sf.a, sg.a), min(sj.a, sk.a)), max(max(sf.a, sg.a), max(sj.a, sk.a)));
  vec4 bil = textureLod(uT0, pos / OUTSZ, 0.0);
  oColor = vec4(clamp(bil.rgb + vec3(ly - bil.a), 0.0, 1.0), ly);
#else
  vec4 c = (sb * wb + sc * wc + se * we + sf * wf + sg * wg + sh * wh +
            si * wi + sj * wj + sk * wk + sl * wl + sn * wn + so * wo) / wsum;
  oColor = clamp(c, min(min(sf, sg), min(sj, sk)), max(max(sf, sg), max(sj, sk)));
#endif
}
`;

  const final = (o) => header(o) + `
const mat3 P3M = mat3(vec3(0.8225, 0.0332, 0.0171), vec3(0.1774, 0.9669, 0.0724), vec3(0.0, 0.0, 0.9108));
vec3 tapM(vec2 uv) { return textureLod(uT0, uv, 0.0).rgb; }
// Main image drawn smaller than it is: n x n box over one output pixel (see
// S in wgsl.js). MAINSZ is the size of uT0.
#define MAINSZ (uP[3].zw)
vec3 S(vec2 uv) {
  vec2 r = MAINSZ / OUTSZ;
  if (max(r.x, r.y) > 1.05) {
    ivec2 n = ivec2(clamp(ceil(r), 2.0, 8.0));
    vec2 st = 1.0 / (vec2(n) * OUTSZ);
    vec2 o = uv - 0.5 / OUTSZ + 0.5 * st;
    vec3 acc = vec3(0.0);
    for (int j = 0; j < n.y; j++) {
      for (int i = 0; i < n.x; i++) { acc += tapM(o + vec2(i, j) * st); }
    }
    return acc / float(n.x * n.y);
  }
  return tapM(uv);
}
vec3 SP(vec2 uv) { return textureLod(uT1, uv, 0.0).rgb; }

vec3 catmull(vec2 uv) {
  vec2 sz = SRC;
  vec2 sp = uv * sz;
  vec2 t1 = floor(sp - 0.5) + 0.5;
  vec2 f = sp - t1;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 t0 = (t1 - 1.0) / sz;
  vec2 t3 = (t1 + 2.0) / sz;
  vec2 t12 = (t1 + w2 / w12) / sz;
  vec3 r = SP(vec2(t0.x, t0.y)) * (w0.x * w0.y);
  r += SP(vec2(t12.x, t0.y)) * (w12.x * w0.y);
  r += SP(vec2(t3.x, t0.y)) * (w3.x * w0.y);
  r += SP(vec2(t0.x, t12.y)) * (w0.x * w12.y);
  r += SP(t12) * (w12.x * w12.y);
  r += SP(vec2(t3.x, t12.y)) * (w3.x * w12.y);
  r += SP(vec2(t0.x, t3.y)) * (w0.x * w3.y);
  r += SP(vec2(t12.x, t3.y)) * (w12.x * w3.y);
  r += SP(t3) * (w3.x * w3.y);
  return r;
}

vec3 perf(vec2 uv) {
  // Video drawn smaller than it is: box-filtered main image (the video here).
  if (any(greaterThan(SRC, OUTSZ * 1.05))) { return S(uv); }
  vec3 cr = catmull(uv);
  vec3 bil = SP(uv);
  return clamp(cr + (cr - bil) * (SHARP * 0.8), 0.0, 1.0);
}

vec3 rcas(vec2 uv) {
  vec2 px = 1.0 / OUTSZ;
  vec3 e = S(uv);
  vec3 b = S(uv + vec2(0.0, -px.y));
  vec3 d = S(uv + vec2(-px.x, 0.0));
  vec3 f = S(uv + vec2(px.x, 0.0));
  vec3 h = S(uv + vec2(0.0, px.y));
  vec3 mn4 = min(min(b, d), min(f, h));
  vec3 mx4 = max(max(b, d), max(f, h));
  vec3 hitMin = min(mn4, e) / max(4.0 * mx4, vec3(1e-4));
  vec3 hitMax = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, vec3(-1e-4));
  vec3 l3 = max(-hitMin, hitMax);
  float lobe = max(-0.1875, min(max(l3.r, max(l3.g, l3.b)), 0.0)) * SHARP;
  float bL = luma(b), dL = luma(d), eL = luma(e), fL = luma(f), hL = luma(h);
  float mxL = max(max(max(bL, dL), eL), max(fL, hL));
  float mnL = min(min(min(bL, dL), eL), min(fL, hL));
  float rng = mxL - mnL;
  float nz = clamp(abs(0.25 * (bL + dL + fL + hL) - eL) / max(rng, 1e-4), 0.0, 1.0);
  lobe *= 1.0 - 0.5 * nz;
#if TIER == 2
  lobe *= mix(0.7, 1.0, smoothstep(0.03, 0.15, rng));
#endif
#if TIER == 3
  lobe *= smoothstep(0.02, 0.08, rng);
#endif
  vec3 o = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
#if TIER == 3
  float line = smoothstep(0.12, 0.35, rng) * (1.0 - smoothstep(0.0, 0.5 * rng, eL - mnL));
  o *= 1.0 - 0.18 * line * SHARP;
#endif
  return clamp(o, 0.0, 1.0);
}

vec3 toLin(vec3 c) {
  vec3 a = max(c, 0.0);
  return mix(pow((a + 0.055) / 1.055, vec3(2.4)), a / 12.92, vec3(lessThanEqual(a, vec3(0.04045))));
}
vec3 toGam(vec3 c) {
  vec3 a = abs(c);
  vec3 hi = 1.055 * pow(max(a, vec3(1e-7)), vec3(1.0 / 2.4)) - 0.055;
  return sign(c) * mix(hi, a * 12.92, vec3(lessThanEqual(a, vec3(0.0031308))));
}

float lumBase(vec2 uv) {
  vec2 t = 1.0 / LUMSZ;
  float s = textureLod(uT2, uv, 0.0).r * 4.0;
  s += (textureLod(uT2, uv + vec2(t.x, 0.0), 0.0).r + textureLod(uT2, uv - vec2(t.x, 0.0), 0.0).r +
        textureLod(uT2, uv + vec2(0.0, t.y), 0.0).r + textureLod(uT2, uv - vec2(0.0, t.y), 0.0).r) * 2.0;
  s += textureLod(uT2, uv + t, 0.0).r + textureLod(uT2, uv - t, 0.0).r +
       textureLod(uT2, uv + vec2(t.x, -t.y), 0.0).r + textureLod(uT2, uv + vec2(-t.x, t.y), 0.0).r;
  return s / 16.0;
}

vec3 localTone(vec3 lin, vec2 uv, float k) {
  if (k <= 0.0) return lin;
  float Y = max(dot(lin, LUMW), 1e-4);
  float lY = log2(Y);
  float base = lumBase(uv);
  float detail = clamp(lY - base, -4.0, 4.0);
  float nl = mix(base, -2.47, 0.3 * k) + detail * (1.0 + 0.7 * k);
  vec3 o = lin * clamp(exp2(nl - lY), 0.25, 4.0);
  float mx = max(o.r, max(o.g, o.b));
  float mn = min(o.r, min(o.g, o.b));
  float sat = (mx - mn) / max(mx, 1e-4);
  float Y2 = dot(o, LUMW);
  return max(mix(vec3(Y2), o, 1.0 + 0.45 * k * (1.0 - sat)), 0.0);
}

vec3 shoulder(vec3 lin) {
  float mx = max(lin.r, max(lin.g, lin.b));
  if (mx <= 0.8) return lin;
  float m2 = 0.8 + 0.2 * (1.0 - exp(-(mx - 0.8) / 0.2));
  return lin * (m2 / mx);
}

vec3 expandHDR(vec3 lin, float peak) {
  float Y = dot(lin, LUMW);
  float k = 0.5;
  if (Y <= k || peak <= 1.0) return lin;
  float t = min((Y - k) / (1.0 - k), 1.5);
  float Y2 = k + (1.0 - k) * t + (peak - 1.0) * t * t * t;
  return lin * (Y2 / Y);
}

vec4 outSDR(vec3 g, vec2 pos) {
  return vec4(clamp(g + (hash12(pos) - 0.5) / 255.0, 0.0, 1.0), 1.0);
}

void main() {
  vec2 pos = vec2(gl_FragCoord.x, OUTSZ.y - gl_FragCoord.y);
  vec2 uv = pos / OUTSZ;
  if (COMPARE > 0.5) {
    if (abs(pos.x - OUTSZ.x * 0.5) < 1.0) { oColor = outSDR(vec3(0.85), pos); return; }
    if (uv.x < 0.5) { oColor = outSDR(SP(uv), pos); return; }
  }
#if TIER == 0
  vec3 g = perf(uv);
#else
  vec3 g = rcas(uv);
#endif
  int mode = int(TONE + 0.5);
  if (mode == 0) { oColor = outSDR(g, pos); return; }
  vec3 lin = toLin(g);
  if (mode == 1) lin = shoulder(localTone(lin, uv, STRENGTH));
  else lin = shoulder(expandHDR(localTone(lin, uv, STRENGTH * 0.5), PEAK));
  oColor = outSDR(toGam(lin), pos);
}
`;

  VU.GLSL = { VS, pre, lum, up, final };
})();
