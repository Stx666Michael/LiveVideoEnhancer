# Realtime Video Upscaler (Chrome extension)

Upscales and sharpens web video on the GPU in real time (e.g. 1080p → 4K), with optional SDR→HDR.
Plain JavaScript + WGSL/GLSL shaders, no build step, no dependencies.

## Install

1. Open `chrome://extensions` and turn on **Developer mode** (top right).
2. Click **Load unpacked** and select this folder (the one containing `manifest.json`).
3. Play a video (e.g. YouTube), then click the extension icon to pick quality / HDR options.
   Turn on **Before / after split** to compare: left half = browser's normal scaling, right = upscaled.

## Quality tiers

| Tier | What it does | Cost |
|---|---|---|
| Performance | Catmull-Rom bicubic + sharpening, one pass | lowest |
| Balanced | Edge-adaptive upscale (FSR 1 EASU-style) on luma + RCAS sharpening | low |
| Quality | Adds compression-artifact cleanup, debanding, full-color edge reconstruction | medium |
| Anime | Stronger line reconstruction, flat-fill protection, darker/thinner lines | medium |
| Auto | Starts at Balanced, moves between Performance and Quality from measured GPU time / missed frames | — |

Measured on an Apple Silicon Mac (WebGPU, fp16), GPU time per frame at 3840×2160 output: about 1.3–2.1 ms for every tier
(the frame budget at 60 fps is 16.7 ms).

## HDR

- **Auto**: true HDR on an HDR screen, HDR look otherwise.
- **HDR output**: expands highlights above SDR white up to *Peak brightness* (1.5–5×) through an extended-range
  `rgba16float` / Display-P3 WebGPU canvas. Needs an HDR display (MacBook Pro XDR, Pro Display XDR, or a Windows
  PC with *Use HDR* on) and Chrome 129+. Mid-tones and skin stay at SDR level; only highlights expand.
- **HDR look**: local tone mapping (lifted shadows, recovered highlights, local contrast) + vibrance. Works on any screen.
- Sources that are already HDR (e.g. YouTube HDR) are handed to the extension tone-mapped to SDR; turn HDR off for them
  if the expansion looks too strong.

## How it works

- A content script finds the largest playing video on the page and puts a click-through `<canvas>` exactly over its
  picture, sized in device pixels (capped by *Max output*). Site controls and captions stay on top.
- Each new video frame (`requestVideoFrameCallback`; nothing runs while paused or hidden) goes through:
  `pre` (import + cleanup, source size) → `lum` (1/8-size luminance, only for HDR modes) → `up` (edge-adaptive
  upscale, output size) → `final` (sharpen + tone/HDR, to the canvas).
- **WebGPU** first (Metal on macOS, D3D12 on Windows): zero-copy `importExternalTexture`, fp16 shader math when the GPU
  supports `shader-f16`, GPU timing via `timestamp-query`, `powerPreference: 'high-performance'` so laptops use the
  discrete GPU. **WebGL2** fallback (ANGLE → Metal / D3D11) with the same passes, without true HDR.
- One GPU device per page, shared and reused across ads, quality switches and new videos. Chrome blocks GPU
  access for a page that keeps creating GPU contexts, so the extension never creates one per video.
- GPU device lost or GPU access blocked → the site's normal picture shows while it retries with backoff
  (0.5 s up to 60 s), using WebGL2 if WebGPU isn't available and switching back to WebGPU later.
- A cross-origin source (often an ad) is skipped; upscaling resumes when the next source starts.
- The popup shows why it isn't active, including the browser's error message.

## Limits

- **DRM video can't be processed** (Netflix, Disney+, Prime Video, Max, paid YouTube movies): the browser doesn't give
  extensions access to protected frames. The extension detects this and leaves those videos alone.
- Cross-origin video without CORS headers can't be read either; the extension skips it.
- If a site makes the `<video>` element itself fullscreen (instead of its player container), the overlay can't be shown
  in fullscreen.
- Upscaling reconstructs edges and removes blur and artifacts; it can't recover detail that isn't in the source.

## Checking on a Windows PC

1. `chrome://gpu`: *WebGPU* should be "Hardware accelerated".
2. Load the extension, play a 1080p YouTube video fullscreen on a 4K screen, turn on **Stats overlay**:
   it should read `WebGPU`, the output size, and a GPU time in milliseconds.
3. For HDR, turn on *Settings → Display → Use HDR*, set HDR to **Auto**, and the stats should say `HDR · HDR screen`.
4. On laptops with two GPUs, if the stats show high GPU time, set Chrome to "High performance" in
   *Settings → Display → Graphics*.

## Test harness (development)

`test/harness.html` runs the same code without the extension, on a generated test video (text, a Siemens star,
gradients, cartoon shapes). Serve the folder and open it:

```bash
python3 -m http.server 8765
```

Then open `http://localhost:8765/test/harness.html`. URL options: `?backend=webgl2`, `&tier=quality`,
`&hdr=sdr|hdr|auto`, `&compare=0`, `&src=<video url>`. `test/popup-preview.html` renders the popup with a stubbed
`chrome` API.

## Credits

The EASU and RCAS algorithms follow AMD FidelityFX Super Resolution 1.0 (MIT license, © 2021 Advanced Micro Devices, Inc.).
The shader code here is an independent port.
