# Realtime Video Upscaler (Chrome extension)

Upscales web video on the GPU in real time with trained networks (FSRCNNX, Anime4K), and converts SDR video to
HDR. **Upscale** and **HDR** are independent switches: use either, both, or neither.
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

**Measured** (`test/hdr.html`, peak 4x, linear output read back from the GPU): greys 0.999–1.03x, skin 1.00–1.08x
(without skin protection the lightest would get ~1.8x), a 6 px light in a dark scene 3.6x (peak eased into the 4x
display), half-frame white area 2.1x, lamp vs. white disc of the same size 3.2x vs. 2.2x, bright-area rim vs. middle
0.96 (0.85 with plain map sampling), frame-to-frame variation of a moving light 0.8%, banding in a bright gradient
4.6‰ (5.4‰ without debanding).

## How it works

- A content script finds the largest playing video on the page and puts a click-through `<canvas>` exactly over its
  picture, sized in device pixels (capped by *Max output*; at the video's own size when only HDR is on).
- Per new video frame (`requestVideoFrameCallback`; nothing runs while paused or hidden), each block only when needed:
  `pre` (import, cleanup) → HDR analysis → upscale (network + chroma-from-luma + second stage, or EASU) →
  `final` (sharpen, deband, HDR / HDR look, to the canvas).
- Networks: `tools/mpv-to-ir.mjs` converts the authors' mpv shaders (kept unchanged in `third_party/`) into JSON;
  `src/gpu/cnn.js` turns each pass into WGSL, pools intermediate textures, and uses half-precision maths where the GPU
  supports it.
- **WebGPU** first (Metal on macOS, D3D12 on Windows), one shared device per page; **WebGL2** fallback without networks
  or true HDR. Lost devices and blocked GPU access are retried with backoff; the site's picture shows meanwhile.

## Limits

- **DRM video can't be processed** (Netflix, Disney+, Prime Video, Max, paid YouTube movies).
- Cross-origin video without CORS headers can't be read; the extension skips it (often ads) and resumes after.
- If a site makes the `<video>` element itself fullscreen, the overlay can't be shown in fullscreen.
- Upscaling reconstructs edges and removes blur; it can't recover detail that isn't in the source.

## Checking on a Windows PC

1. `chrome://gpu`: *WebGPU* should be "Hardware accelerated".
2. Play a 1080p video fullscreen on a 4K screen with **Stats overlay** on: it shows the backend, the upscaler in use
   and the GPU time.
3. For HDR, turn on *Settings → Display → Use HDR*, calibrate, and set HDR to **Auto**.
4. On laptops with two GPUs, set Chrome to "High performance" in *Settings → Display → Graphics*.

## Development

Serve the folder (`python3 -m http.server 8766`) and open:

- `test/harness.html`: the content script on a generated test video. `?up=quality|anime|fast|performance|off`,
  `&hdr=auto|hdr|sdr|off`, `&backend=webgl2`, `&compare=0`, `&src=<video url>`.
- `test/quality.html`: the upscaling measurements above. Put six PNG photos in `test/local/0.png`…`5.png` for the
  real-photo scene.
- `test/hdr.html`: the HDR measurements above (needs an HDR-capable browser and screen).
- `test/popup-preview.html`: the popup with a stubbed `chrome` API.

To update a network: replace its `.glsl` in `third_party/`, then `node tools/mpv-to-ir.mjs third_party/<dir>/<file>.glsl`.

## Credits and licences

Third-party parts keep their own licences (see `THIRD_PARTY_NOTICES.md`):

- FSRCNNX by igv (`third_party/fsrcnnx/`): LGPL-3.0-or-later, files unchanged, converted at build time.
- Anime4K by bloc97 (`third_party/anime4k/`): MIT.
- EASU / RCAS follow AMD FidelityFX Super Resolution 1.0 (MIT); the shader code here is an independent port.
- The HDR pipeline was designed after studying Headroom HDR (96dot/SDR-to-HDR-Video, MIT); the code is our own.
