#!/usr/bin/env node
// Converts mpv "user shader" upscaling networks (FSRCNNX by igv, Anime4K CNN by
// bloc97) into a small JSON description that src/gpu/cnn.js turns into WGSL.
//
//   node tools/mpv-to-ir.mjs third_party/fsrcnnx/FSRCNNX_x2_8-0-4-1.glsl
//
// writes FSRCNNX_x2_8-0-4-1.json next to it. The .glsl files themselves are kept
// unchanged. The converter knows exactly the line shapes these files are made
// of and throws on anything else, so a file it doesn't fully understand is
// never half-converted.
//
// IR:
// {
//   name, input: 'luma' | 'rgb', scale: 1 | 2,
//   passes: [
//     { op: 'conv', save, bias[4], taps: [{ src, off:[dx,dy], kind:'luma'|'mat'|'add', act: 1|-1|0, w }],
//       prelu?: [4], addMain?: true }
//     { op: 'subpixel', save, src, order: 'xy'|'yx' }            // 4 channels -> 2x2 pixels (luma)
//     { op: 'd2s', save, srcs: [name per output channel], order, addMain: true }  // 2x RGB residual
//   ],
//   output: name
// }
// 'MAIN' / 'LUMA' name the network's input image. Names are renamed so each is
// written exactly once (MAIN saved by a pass becomes MAIN_1, ...).
import { readFileSync, writeFileSync } from 'node:fs';

const NUM = String.raw`-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`;
const list = (n) => String.raw`(${NUM}(?:\s*,\s*${NUM}){${n - 1}})`;
const nums = (s, n) => {
  const v = s.split(',').map((x) => Number(x.trim()));
  if (v.length !== n || v.some((x) => !Number.isFinite(x))) throw new Error(`expected ${n} numbers in: ${s.slice(0, 80)}`);
  return v;
};
const OFFV = String.raw`vec2\(\s*(${NUM})\s*,\s*(${NUM})\s*\)`;

function parseBlocks(text) {
  const blocks = [];
  let cur = null;
  for (const raw of text.split('\n')) {
    const l = raw.trim();
    const d = /^\/\/!(\w+)\s*(.*)$/.exec(l);
    if (d) {
      // A directive after code, or a repeated directive, starts the next pass.
      if (!cur || cur.body.length || cur.defines.length || (d[1] !== 'BIND' && cur.dir[d[1]] !== undefined)) {
        cur = { dir: {}, binds: [], defines: [], body: [] };
        blocks.push(cur);
      }
      if (d[1] === 'BIND') cur.binds.push(d[2].trim());
      else cur.dir[d[1]] = d[2].trim();
      continue;
    }
    if (!cur) continue;
    if (l.startsWith('#define')) { cur.defines.push(l); continue; }
    if (l === '' || l.startsWith('//')) continue;
    cur.body.push(l);
  }
  return blocks.filter((b) => b.dir.HOOK);
}

function convert(text, name) {
  const blocks = parseBlocks(text);
  if (!blocks.length) throw new Error('no passes');
  const hook = blocks[0].dir.HOOK;
  if (!blocks.every((b) => b.dir.HOOK === hook)) throw new Error('mixed hooks');
  if (hook !== 'LUMA' && hook !== 'MAIN') throw new Error(`unsupported hook ${hook}`);
  const input = hook === 'LUMA' ? 'luma' : 'rgb';
  const passes = [];
  let scale = 1;

  for (const b of blocks) {
    const desc = b.dir.DESC || `pass ${passes.length + 1}`;
    if (b.dir.COMPONENTS && b.dir.COMPONENTS !== '4') throw new Error(`${desc}: COMPONENTS ${b.dir.COMPONENTS}`);
    const body = b.body.filter((l) => !['vec4 hook()', 'vec4 hook() {', '{', '}'].includes(l));
    const save = b.dir.SAVE || hook;
    const doubled = /\b2 \*$/.test(b.dir.WIDTH || '');

    // FSRCNNX aggregation: 4 channels -> 2x2 luma pixels.
    if (body.some((l) => /fcoord/.test(l))) {
      const expect = [
        /^vec2 fcoord = fract\((\w+)_pos \* \1_size\);$/,
        /^vec2 base = (\w+)_pos \+ \(vec2\(0\.5\) - fcoord\) \* \1_pt;$/,
        /^ivec2 index = ivec2\(fcoord \* vec2\(2\)\);$/,
        /^vec4 res = (\w+)_tex\(base\);$/,
        /^return vec4\(res\[index\.(x|y) \* 2 \+ index\.(x|y)\], 0, 0, 1\);$/,
      ];
      if (body.length !== expect.length || !body.every((l, i) => expect[i].test(l))) throw new Error(`${desc}: unknown aggregation`);
      const src = expect[0].exec(body[0])[1];
      const o = expect[4].exec(body[4]);
      passes.push({ op: 'subpixel', save, src, order: o[1] + o[2] });
      scale = 2;
      continue;
    }

    // Anime4K depth-to-space: per output channel, one of 1..3 textures.
    if (body.some((l) => /^vec2 f\d+ = fract/.test(l))) {
      const chan = [];
      const srcOf = {};
      let order = null;
      for (const l of body) {
        let m;
        if ((m = /^vec2 f(\d+) = fract\((\w+)_pos \* \2_size\);$/.exec(l))) continue;
        if ((m = /^ivec2 i(\d+) = ivec2\(f\1 \* vec2\(2\.0\)\);$/.exec(l))) continue;
        if ((m = /^float c(\d+) = (\w+)_tex\(\(vec2\(0\.5\) - f(\d+)\) \* \2_pt \+ \2_pos\)\[i\3\.(x|y) \* 2 \+ i\3\.(x|y)\];$/.exec(l))) {
          srcOf[m[1]] = m[2];
          const ord = m[4] + m[5];
          if (order && order !== ord) throw new Error(`${desc}: mixed orders`);
          order = ord;
          chan[+m[1]] = m[2];
          continue;
        }
        if ((m = /^float c(\d+) = c(\d+);$/.exec(l))) { chan[+m[1]] = chan[+m[2]]; continue; }
        if (/^return vec4\(c0, c1, c2, c3\) \+ MAIN_tex\(MAIN_pos\);$/.test(l)) continue;
        throw new Error(`${desc}: unknown depth-to-space line: ${l.slice(0, 80)}`);
      }
      if (chan.length !== 4 || chan.some((c) => !c)) throw new Error(`${desc}: incomplete depth-to-space`);
      passes.push({ op: 'd2s', save, srcs: chan, order, addMain: true });
      scale = 2;
      continue;
    }

    if (doubled) throw new Error(`${desc}: unexpected 2x pass`);

    // Anime4K macros.
    const macros = {};
    for (const d of b.defines) {
      let m;
      if ((m = new RegExp(String.raw`^#define (go_\d+)\(x_off, y_off\) \(max\((-?)\((\w+)_texOff\(vec2\(x_off, y_off\)\)\), 0\.0\)\)$`).exec(d))) {
        macros[m[1]] = { src: m[3], act: m[2] ? -1 : 1, offset: true };
      } else if ((m = /^#define (go_\d+)\(x_off, y_off\) \((\w+)_texOff\(vec2\(x_off, y_off\)\)\)$/.exec(d))) {
        macros[m[1]] = { src: m[2], act: 0, offset: true };
      } else if ((m = /^#define (g_\d+) \(max\((-?)\((\w+)_tex\(\3_pos\)\), 0\.0\)\)$/.exec(d))) {
        macros[m[1]] = { src: m[3], act: m[2] ? -1 : 1, offset: false };
      } else {
        throw new Error(`${desc}: unknown define: ${d.slice(0, 80)}`);
      }
    }

    const pass = { op: 'conv', save, bias: [0, 0, 0, 0], taps: [] };
    const addBias = (v) => { pass.bias = pass.bias.map((x, i) => x + v[i]); };
    const tapFromMacro = (call, w) => {
      let m;
      if ((m = new RegExp(String.raw`^(go_\d+)\(\s*(${NUM})\s*,\s*(${NUM})\s*\)$`).exec(call))) {
        const mc = macros[m[1]];
        if (!mc || !mc.offset) throw new Error(`${desc}: unknown macro ${m[1]}`);
        return { src: mc.src, off: [Number(m[2]), Number(m[3])], kind: 'mat', act: mc.act, w };
      }
      if ((m = /^(g_\d+)$/.exec(call))) {
        const mc = macros[m[1]];
        if (!mc || mc.offset) throw new Error(`${desc}: unknown macro ${m[1]}`);
        return { src: mc.src, off: [0, 0], kind: 'mat', act: mc.act, w };
      }
      throw new Error(`${desc}: unknown tap ${call.slice(0, 60)}`);
    };
    const offOf = (m3, m4) => (m3 === undefined ? [0, 0] : [Number(m3), Number(m4)]);

    let started = false;
    for (const l of body) {
      let m;
      // FSRCNNX
      if ((m = new RegExp(String.raw`^vec4 res = vec4\(${list(4)}\);$`).exec(l))) { addBias(nums(m[1], 4)); started = true; continue; }
      if ((m = new RegExp(String.raw`^res \+= vec4\(${list(4)}\) \* float\((\w+)_texOff\((?:${OFFV}|0)\)\);$`).exec(l))) {
        pass.taps.push({ src: m[2], off: offOf(m[3], m[4]), kind: 'luma', act: 0, w: nums(m[1], 4) }); continue;
      }
      if ((m = new RegExp(String.raw`^res \+= mat4(?:x4)?\(${list(16)}\) \* (\w+)_texOff\((?:${OFFV}|0)\);$`).exec(l))) {
        pass.taps.push({ src: m[2], off: offOf(m[3], m[4]), kind: 'mat', act: 0, w: nums(m[1], 16) }); continue;
      }
      if ((m = /^res \+= (\w+)_texOff\(0\);$/.exec(l))) { pass.taps.push({ src: m[1], off: [0, 0], kind: 'add', act: 0 }); continue; }
      if ((m = new RegExp(String.raw`^res = max\(res, vec4\(0\.0\)\) \+ vec4\(${list(4)}\) \* min\(res, vec4\(0\.0\)\);$`).exec(l))) {
        pass.prelu = nums(m[1], 4); continue;
      }
      if (l === 'return res;' || l === 'return vec4(res);') continue;
      // Anime4K
      if ((m = new RegExp(String.raw`^vec4 result = mat4\(${list(16)}\) \* (.+);$`).exec(l))) {
        pass.taps.push(tapFromMacro(m[2].trim(), nums(m[1], 16))); started = true; continue;
      }
      if ((m = new RegExp(String.raw`^result \+= mat4\(${list(16)}\) \* (.+);$`).exec(l))) {
        pass.taps.push(tapFromMacro(m[2].trim(), nums(m[1], 16))); continue;
      }
      if ((m = new RegExp(String.raw`^result \+= vec4\(${list(4)}\);$`).exec(l))) { addBias(nums(m[1], 4)); continue; }
      if (l === 'return result;') continue;
      if (l === 'return result + MAIN_tex(MAIN_pos);') { pass.addMain = true; continue; }
      throw new Error(`${desc}: unknown line: ${l.slice(0, 90)}`);
    }
    if (!started || !pass.taps.length) throw new Error(`${desc}: empty pass`);
    passes.push(pass);
  }

  // Rename so every texture is written once (SSA), then check reads.
  const base = input === 'luma' ? 'LUMA' : 'MAIN';
  const cur = { [base]: base };
  const count = {};
  const r = (n) => {
    const v = cur[n === 'LUMA' || n === 'MAIN' ? base : n];
    if (!v) throw new Error(`reads ${n} before it is written`);
    return v;
  };
  for (const p of passes) {
    if (p.op === 'conv') for (const t of p.taps) t.src = r(t.src);
    if (p.op === 'subpixel') p.src = r(p.src);
    if (p.op === 'd2s') p.srcs = p.srcs.map(r);
    if (p.addMain) p.main = r(base);
    const key = p.save === 'LUMA' || p.save === 'MAIN' ? base : p.save;
    count[key] = (count[key] || 0) + 1;
    const out = key === base || count[key] > 1 ? `${key}_${count[key]}` : key;
    cur[key] = out;
    p.save = out;
  }
  const last = passes[passes.length - 1];
  if (!(last.op === 'subpixel' || last.op === 'd2s' || last.addMain)) throw new Error('last pass is not an output pass');
  return { name, input, scale, passes, output: last.save };
}

const files = process.argv.slice(2);
if (!files.length) {
  console.error('usage: node tools/mpv-to-ir.mjs <shader.glsl>...');
  process.exit(1);
}
for (const f of files) {
  const name = f.split('/').pop().replace(/\.glsl$/, '');
  const ir = convert(readFileSync(f, 'utf8'), name);
  const out = f.replace(/\.glsl$/, '.json');
  writeFileSync(out, JSON.stringify(ir));
  const taps = ir.passes.reduce((n, p) => n + (p.taps ? p.taps.length : 0), 0);
  console.log(`${name}: ${ir.passes.length} passes, ${taps} taps, input ${ir.input}, x${ir.scale}, output ${ir.output} -> ${out}`);
}
