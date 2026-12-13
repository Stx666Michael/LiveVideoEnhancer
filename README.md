# Live Video Enhancer (Chrome extension)

Enhances web video live, on your GPU: upscales it with trained networks (FSRCNNX, Anime4K), converts SDR video to
HDR (analytic, or with a small trained network), and generates in-between frames for smoother motion. **Upscale**, **HDR** and **Frame generation** are
independent switches: use any combination.
Plain JavaScript + WGSL/GLSL shaders, no build step, no dependencies.

## Install

1. Open `chrome://extensions` and turn on **Developer mode** (top right).
2. Click **Load unpacked** and select this folder (the one containing `manifest.json`).
3. Play a video (YouTube, bilibili, Twitch…), then click the extension icon.
   **Before / after split** shows the browser's normal picture on the left and the processed one on the right.
4. For HDR: open the popup's HDR section and click **Calibrate** once, on your HDR screen.

## Upscale

| Mode | What runs | Notes |
|---|---|---|
| Auto | FSRCNNX 16 → FSRCNNX 8 → Fast → Performance | Steps down by measured GPU time; the next video on the page starts where it ended |
| Quality | FSRCNNX (igv's trained network), colour from luma, Catmull-Rom for scales above 2x | Best for live action |
| Anime | Anime4K Upscale CNN M (bloc97), colour from luma, EASU above 2x | Optional *Restore blurry anime* runs Anime4K Restore first |
| Fast | Edge-adaptive upscale (AMD FSR 1 EASU-style) + contrast-adaptive sharpening | Light |
| Performance | Sharpened Catmull-Rom, one pass | Lightest |

Networks need WebGPU; on the WebGL2 fallback, Quality and Anime use the matching EASU variant. Networks run when the
picture is enlarged at least 1.3x; twice (4x) when it is enlarged 3.5x or more.

**Measured** (`test/quality.html`): scenes drawn at full size, shrunk, and upscaled back on the real pipeline,
sharpening off. Luma PSNR in dB (higher is better) and colour error (lower is better):

| 2x | Text | Anime | Real photos* |
|---|---|---|---|
| Browser (bilinear) | 24.2 | 32.2 | 25.5 |
| FSR 1 (EASU) | 26.2 | 34.9 | 26.6 |
| FSRCNNX 16, bilinear colour (the reference extension's method) | 29.1 / colour 0.58 | 38.9 / 0.86 | 27.3 / 4.55 |
| **FSRCNNX 16 + chroma-from-luma (ours)** | 29.1 / **0.27** | 38.9 / **0.63** | 27.3 / 4.59 |
| **Anime4K M + chroma-from-luma (ours)** | **29.5** | **39.9** | **27.6** |

| 3x | Text | Anime | Real photos* |
|---|---|---|---|
| Reference method (FSRCNNX 2x, then bilinear) | 24.5 | 33.1 | 24.2 |
| **Ours (FSRCNNX 2x + CfL + EASU / Catmull-Rom)** | **24.9** | **33.9** | **24.3** |

\* six 512 px photos from macOS's account pictures, tiled; they are not in this repository (`test/local/`).

GPU time per frame on an Apple Silicon Mac, 1080p → 4K: FSR 1 1.7 ms, Anime4K M 5 ms, FSRCNNX 8 6–8 ms,
FSRCNNX 16 15–17 ms (fits 24/30 fps video; Auto steps down for 60 fps). HDR adds 2–4 ms.

## HDR

- **Auto**: true HDR on an HDR screen, the HDR look otherwise. **HDR output** forces true HDR; **HDR look** works on
  any screen (local contrast, lifted shadows, vibrance).
- True HDR draws to an extended-range `rgba16float` Display-P3 canvas (Chrome 129+, an HDR display: MacBook Pro XDR,
  an HDR monitor, or Windows with *Use HDR* on).
- How it decides how bright each pixel gets (`src/shaders/hdr.js`):
  - a 4-level analysis pyramid per frame: brightness, highlight mask, clipped mask; a scene average eased over 0.7 s
    that snaps on cuts;
  - shadows, midtones and skin stay put; highlights expand toward **Peak brightness**; isolated lights get the most,
    big bright areas (sky, a white page) and bright scenes less;
  - lights vs. white objects: a highlight much brighter than its surroundings is treated as a light (lamp on a dark
    wall) and gets more than a white object on a light background;
  - bright areas are read luma-guided, so their rims get the same brightness as their middle (no glowing edges);
  - blown-out areas get a dim rim and brighter centre (**Highlight shaping**), coloured lights can brighten like white
    ones (**Coloured lights**), vivid colours move toward the P3 edge (**Wide colour**), colour boost and a Hunt-effect
    correction are done in Oklab (hue-preserving), skin excluded;
  - debanding and dither before expansion, then a soft roll-off into the calibrated display maximum.
- Video that is already HDR (PQ/HLG) is detected and left alone.
- **Engine** (true HDR only): **Neural** (default), below, or **Classic**, the analytic pipeline above. **Mode** is
  under the HDR section's *More settings*.

### Neural engine

The small trained network from LiveGameEnhancer (the author's macOS app for games: SDR→HDR and frame generation; formerly LiveGameHDR), model v2, run in WebGPU compute
(`src/gpu/itm.js`, shaders in `src/shaders/itm.js`). HDRNet-style: a CNN looks at a 256×144 thumbnail of the video
and predicts a 16×9×8 bilateral grid of 3×4 colour transforms; the final pass looks up each pixel's transform by
position and brightness and applies it in linear light.

- Thumbnail: area average of the video frame (sRGB-encoded), 8-bit; the network (12 conv layers, 223 k weights,
  ~45 M multiply-adds, f32 maths on fp16 weights) runs at most 30 times a second; the grid is eased over time
  (τ = 0.12 s) and replaced at once on a scene cut.
- The network's range (0–8× SDR white) is scaled into **Peak brightness** / the calibrated display maximum and
  soft-clipped, as LiveGameEnhancer does; then **Strength** (0 = the SDR picture), **Colour boost** and **Wide colour**
  as in the classic engine. Reach, Highlight shaping and Coloured lights are classic-only.
- The grid is read with hardware trilinear filtering (`float32-filterable` where available, otherwise a half-float
  grid), so the final pass costs about the same as the classic one.
- Needs WebGPU and true HDR output; on the WebGL2 fallback, or until the network has loaded, the classic engine runs.
  The stats overlay and the popup show which engine is in use (and the network's GPU time).

**Parity** (`test/itm.html`, against LiveGameEnhancer's PyTorch code on four frames: two synthetic, a Poly Haven photo,
and one smaller than the thumbnail): thumbnails identical apart from exact rounding ties (an area whose average lies
exactly between two 8-bit levels); grid error equal to PyTorch's own fp32 → fp16-weights difference (max
0.5–2.8×10⁻³ on values up to ±15.6); per-pixel output within 0.18 % of PyTorch (0.25 % with the half-float grid),
and the same after mapping to a 4× display; grid smoothing exact, scene cuts included. On real 1080p game-trailer
frames through the whole extension pipeline (video import, dither, final pass) luminance is within 0.4 % (median,
1.6 % at most) of PyTorch's.

**Cost** (Apple Silicon Mac, timestamp queries): the network pass is 0.6–0.7 ms for 1080p video and 0.8–0.9 ms for
4K video (the thumbnail reads every video pixel), at most 30 times a second. Per frame without it, pre + final pass:
1080p → 1080p 0.65 ms (classic, with its analysis, 0.64 ms), 1080p → 4K 2.2 ms (1.9 ms), 4K → 4K 2.6 ms (2.7 ms).

**Measured** with `test/hdr.html?engine=neural` (same scenes as above, peak 4×): greys 0.996–1.003×, skin
0.96–1.01×, a 6 px light in a dark scene 1.32×, half-frame white area 1.41×, rim vs. middle 0.87, lamp vs. white
disc 3.38× vs. 3.57×, moving light 0.6 % frame to frame, banding 0.7‰ (1.6‰ without debanding). On game-trailer
footage shadows and midtones stay exactly as they are (×1.00) and only the brightest parts expand: pixels near SDR
white 1.0–1.8× (classic 2.2–3.9×), highlight 99th percentile 0.9–1.9× (classic 2.6–3.7×). Model v2 was trained to
leave everything below a knee at 40 % linear alone and expand above it, on game frames tone-mapped from HDR photos
and, for 40 % of samples, video-style SDR (Rec.709/BT.1886, filmic grades, 4:2:0, limited range, noise). In the
synthetic scenes it gives small lights less and large bright surfaces more than Classic does; for a
highlight-forward look, switch to Classic.

**Measured** (`test/hdr.html`, peak 4x, linear output read back from the GPU): greys 0.999–1.03x, skin 1.00–1.08x
(without skin protection the lightest would get ~1.8x), a 6 px light in a dark scene 3.6x (peak eased into the 4x
display), half-frame white area 2.1x, lamp vs. white disc of the same size 3.2x vs. 2.2x, bright-area rim vs. middle
0.96 (0.85 with plain map sampling), frame-to-frame variation of a moving light 0.8%, banding in a bright gradient
4.6‰ (5.4‰ without debanding).

## Frame generation

Motion-compensated interpolation, like a TV's motion smoothing: 24/30 fps video plays smoothly on 60–240 Hz screens.
There are no game motion vectors here (as DLSS has), so motion is estimated from the frames themselves. WebGPU only.

| Frames | What you get |
|---|---|
| 2× / 3× / 4× | 1 / 2 / 3 generated frames between each pair of real ones (capped by the refresh rate) |
| Match display | A new frame on every screen refresh: even motion on any screen (24 fps on 60 Hz included) |

| Quality | Motion search | Displayed frame |
|---|---|---|
| Auto | Starts at Quality; steps down with GPU load (then the upscaler, if it's on Auto too; then, last, the multiplier) | |
| Quality | 960×540 working size, both directions, ¼-px | per-pixel choice among nearby vectors, Catmull-Rom fetch |
| Balanced | 640×360, both directions, sub-pixel | motion at time t chosen by a two-sided match |
| Performance | 480×270, one direction | inline projection, bilinear fetch |

| Motion | |
|---|---|
| Search (default) | Block matching alone, as in the table above |
| Neural | Adds LiveGameEnhancer's FlowNet, a small trained motion network run on 512×288 copies of the video frames: its vectors become extra candidates on every level of the search, which still picks each block's vector, and its occlusion estimate joins the consistency check. About 2 ms more GPU time per video frame |

**Measured** (`test/framegen.html`): scenes drawn at 96 fps; every 4th drawing (24 fps) goes through the real
pipeline, the drawings in between are the truth. Luma PSNR in dB, mean of t = ¼, ½, ¾:

| | Slow pan | Fast pan (40 px/frame) | Rotating star | Occlusion | Fast ball (60 px/frame) | Subtitles over pan (subtitle area) | Fade |
|---|---|---|---|---|---|---|---|
| Repeat (no frame generation) | 27.0 | 20.7 | 22.9 | 27.2 | 30.1 | 22.5 (30.9) | 29.1 |
| Blend (cross-fade) | 28.7 | 22.2 | 24.9 | 28.9 | 32.3 | 24.3 (32.9) | 31.7 |
| Performance | 41.2 | 36.8 | 37.7 | 46.4 | **43.8** | 34.4 (37.3) | 50.8 |
| Performance + Neural | 46.5 | 37.8 | 37.7 | 46.8 | **43.8** | 34.2 (37.3) | 51.5 |
| Balanced | **64.3** | 41.9 | 39.6 | 43.7 | 41.8 | 44.5 (41.8) | 52.9 |
| Balanced + Neural | **64.3** | 47.2 | 39.6 | **47.4** | **43.8** | **49.6** (42.0) | **54.2** |
| Quality | 54.0 | **48.1** | **40.0** | 45.6 | 43.4 | 49.0 (**42.8**) | 48.4 |
| Quality + Neural | 54.6 | 47.8 | **40.0** | 45.4 | 43.7 | 45.6 (**42.8**) | 48.5 |

Scene cuts are detected and show the nearest real frame (no blended frame). GPU time on an Apple Silicon Mac,
1080p source → 4K output: motion search 0.7 / 1.9 / 2.7 ms per *source* frame (Neural adds 2.2–2.3 ms for the
network), each generated frame 0.7 / 0.9 / 1.8 ms (Performance / Balanced / Quality). Displays that repeat a phase
(e.g. 2× on 120 Hz) skip the GPU work.

**Neural motion** helps most where the search is weakest: averaged over the seven moving scenes, +1.8 dB on Balanced
and +1.0 dB on Performance (fast pan on Balanced +5.3, slow pan on Performance +5.3, occlusion on Balanced +3.7). On
Quality it is neutral, except *Subtitles over pan* (−3.4 dB), where its vectors win a few blocks next to the left
edge, where content is leaving the frame. It does not rescue small, fast objects: at its 512×288 input a ball 40 px
across moving 120 px per frame is a few pixels wide and moves several times its size, and the network reports the
background's motion there. So Search stays the default.

- **Latency**: the picture is shown about 1.2 source frames late (50 ms at 24 fps), so the next real frame is already
  there. **Keep audio in sync** (off by default) delays the sound to match through Web Audio, once you have clicked
  the page; that routing stays until the page reloads, and pages that already route the video's sound themselves
  are left alone.
- **Before / after split**: the left half shows the real frames only (no generated frames).
- The multiplier you pick is used as is (limited only by the screen's refresh rate) unless Quality is **Auto**: then,
  when the GPU stays overloaded after lighter tiers, it is lowered one step, and raised again as soon as the next
  step up fits. A fixed quality tier is never changed.
- The stats overlay shows the multiplier and tier in use, source → shown fps, motion and per-frame GPU time, total
  GPU load, the delay, starved refreshes and how evenly the frames are spaced.

## How it works

- A content script finds the largest playing video on the page and puts a click-through `<canvas>` exactly over its
  picture, sized in device pixels (capped by *Max output*; at the video's own size when only HDR is on).
- Per new video frame (`requestVideoFrameCallback`; nothing runs while paused or hidden), each block only when needed:
  `pre` (import, cleanup) → HDR analysis → upscale (network + chroma-from-luma + second stage, or EASU) →
  `final` (sharpen, deband, HDR / HDR look, to the canvas).
- Networks: `tools/mpv-to-ir.mjs` converts the authors' mpv shaders (kept unchanged in `third_party/`) into JSON;
  `src/gpu/cnn.js` turns each pass into WGSL, pools intermediate textures, and uses half-precision maths where the GPU
  supports it.
- Neural HDR (`src/gpu/itm.js`): a compute pass after `pre` (thumbnail of the video → network → eased grid in a 3D
  texture), at most 30 Hz; `final` slices the grid instead of reading the analysis pyramid.
- **WebGPU** first (Metal on macOS, D3D12 on Windows), one shared device per page; **WebGL2** fallback without networks,
  true HDR or frame generation. Lost devices and blocked GPU access are retried with backoff; the site's picture shows
  meanwhile.
- Frame generation (`src/gpu/framegen.js`, shaders in `src/shaders/flow.js`): `final` draws into a ring of 3 history
  textures (8-bit for SDR, half-float for HDR) instead of the canvas. Per source frame: a luma pyramid of `pre`
  (luma + high-pass), block motion search coarse to fine (full search on the coarsest level, then candidates from the
  parent, its neighbours, the previous pair and zero; cost relative to local texture, so low-contrast video matches as
  well as crisp video), a vector median and forward/backward consistency (occlusion), and a 1×1 summary (cut,
  duplicate, confidence). Per displayed frame: motion at time t, then a warp of both frames into the canvas.
  Fragment passes only (no compute or atomics), so Metal and D3D12 behave alike; the search uses `textureGather` and
  fp16 where available. Its pipelines compile asynchronously; until they're ready the plain path keeps running.
- Neural motion (`src/gpu/flownet.js`, shaders in `src/shaders/flownet.js`): LiveGameEnhancer's FlowNet (684k
  parameters, fp16 weights in `models/flownet/`) as WebGPU compute passes in the same command encoder, before the
  search. Per source frame its encoder runs once on a 512×288 area average of `pre`, and its features are kept per
  history slot, so each pair needs only the decoder: three cost volumes (±64 / ±32 / ±8 input px), convolutions and
  2× upsampling, giving motion both ways and occlusion at 128×72. Each convolution thread computes several pixels ×
  output channels, and on the small, deep layers a workgroup splits the input channels and sums in shared memory:
  1.9 ms per pair on an Apple Silicon GPU, down from 4.0 ms one output per thread. The network was trained for the
  Neural Engine in LiveGameEnhancer; a web page can't reach the Neural Engine, so here it runs on the GPU.
- Pacing (`src/pacing.js`): `requestVideoFrameCallback` gives each frame's display time and media time; a
  `requestAnimationFrame` loop maps each refresh to media time (minus the delay), picks the frame pair and phase,
  never steps back in time, and skips refreshes whose frame is already on screen. The loop stops while paused, hidden,
  scrolled away or buffering.

## Limits

- **DRM video can't be processed** (Netflix, Disney+, Prime Video, Max, paid YouTube movies).
- Cross-origin video without CORS headers can't be read; the extension skips it (often ads) and resumes after.
- If a site makes the `<video>` element itself fullscreen, the overlay can't be shown in fullscreen.
- Upscaling reconstructs edges and removes blur; it can't recover detail that isn't in the source.
- Frame generation: fine repeating patterns moving fast (railings, grilles) and objects crossing each other can show
  artifacts; animation drawn on twos keeps its cadence (duplicate frames aren't treated as motion). With audio sync
  on, a later video on the same page from another site without CORS would play silently until reload.

## Checking on a Windows PC

1. `chrome://gpu`: *WebGPU* should be "Hardware accelerated".
2. Play a 1080p video fullscreen on a 4K screen with **Stats overlay** on: it shows the backend, the upscaler in use
   and the GPU time.
3. For HDR, turn on *Settings → Display → Use HDR*, calibrate, and set HDR to **Auto**.
4. On laptops with two GPUs, set Chrome to "High performance" in *Settings → Display → Graphics*.
5. Frame generation: turn it on with **Match display**, play a 24 fps film. The overlay's *Frame gen* line should show
   `24 → <refresh rate> fps`, *starved* under ~2% and *GPU busy* under ~60% (Auto steps down above that; on
   integrated GPUs it typically lands on Balanced or Performance). Then open `test/framegen.html` to get this PC's
   timings.

## Development

Serve the folder (`python3 -m http.server 8766`) and open:

- `test/harness.html`: the content script on a generated test video. `?up=quality|anime|fast|performance|off`,
  `&hdr=auto|hdr|sdr|off`, `&engine=neural|classic`, `&fg=2|3|4|display`, `&fgq=auto|quality|balanced|performance`, `&motion=neural|search`, `&fps=24`,
  `&backend=webgl2`, `&compare=0`, `&src=<video url>`.
- `test/framegen.html`: the frame generation measurements above. `?tier=balanced` runs one tier, `?notime` skips the
  timing, `?engine=search|neural` one motion engine, `?noauto` only loads the helpers (`__fg.score(scene, tier, engine)`
  with `__VU.FG_TUNING` changed live, for tuning).
- `test/flownet.html`: the neural motion network against LiveGameEnhancer's PyTorch output (flow both ways and
  occlusion: max 0.031 px and 0.008 off) and its GPU time per pair. `?profile` times each layer.
- `test/quality.html`: the upscaling measurements above. Put six PNG photos in `test/local/0.png`…`5.png` for the
  real-photo scene.
- `test/hdr.html`: the HDR measurements above (needs an HDR-capable browser and screen); `?engine=neural` for the
  neural engine.
- `test/itm.html`: the neural engine's parity with PyTorch and its GPU cost. `?notime` skips the timing,
  `?grid=rgba16float` tests the half-float grid.
- `test/popup-preview.html`: the popup with a stubbed `chrome` API.
- `tools/make-icons.html`: renders `icons/icon.svg` (and `icons/icon-16.svg` for the toolbar's 16 px) into the PNG
  sizes the manifest uses, previews them on light and dark backgrounds, and downloads them for `icons/`.

To update a network: replace its `.glsl` in `third_party/`, then `node tools/mpv-to-ir.mjs third_party/<dir>/<file>.glsl`.

To update the neural HDR model (with a checkout of LiveGameEnhancer next to this folder; uses its Python venv, which has
torch): `../LiveGameEnhancer/training/.venv/bin/python tools/export_itm_weights.py` (reads `training/runs_v2/best.pt`, writes
`models/itm/itm_grid.bin` + `.json`), then `../LiveGameEnhancer/training/.venv/bin/python tools/make_itm_fixture.py` and
`test/itm.html`.

To update the neural motion model the same way: `tools/export_flownet_weights.py` (reads `training/runs_fg/best.pt`,
writes `models/flownet/flownet.bin` + `.json`), then `tools/make_flownet_fixture.py` and `test/flownet.html`.

## Credits and licences

Third-party parts keep their own licences (see `THIRD_PARTY_NOTICES.md`):

- FSRCNNX by igv (`third_party/fsrcnnx/`): LGPL-3.0-or-later, files unchanged, converted at build time.
- Anime4K by bloc97 (`third_party/anime4k/`): MIT.
- EASU / RCAS follow AMD FidelityFX Super Resolution 1.0 (MIT); the shader code here is an independent port.
- The HDR pipeline was designed after studying Headroom HDR (96dot/SDR-to-HDR-Video, MIT); the code is our own.
- The neural HDR model (`models/itm/`) is the author's own (LiveGameEnhancer), trained on CC0 HDR images from Poly Haven.
