"""Parity fixture for the neural frame-generation motion (src/gpu/flownet.js), from LiveGameEnhancer's PyTorch FlowNet.

Two 1280x720 frames (a Poly Haven HDR photo, CC0, tone mapped with ACES and
panned, plus a fast textured disc crossing it). For them it records what the
extension must compute: the 512x288 network input (area average, 8-bit) as
lossless PNGs, and FlowNet's output (6 x 72 x 128: flow A->B xy, flow B->A xy
in 512-px units, occlusion logits A, B) as little-endian float32, computed
with the weights rounded to fp16 as the extension stores them.
test/flownet.html runs the WGSL version on the same frames and compares.

  ../LiveGameEnhancer/training/.venv/bin/python tools/make_flownet_fixture.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT.parent / "LiveGameEnhancer" / "training"
sys.path.insert(0, str(TRAIN))
sys.path.insert(0, str(TRAIN / "framegen"))
from flownet import FlowNet  # noqa: E402
from model import linear_to_srgb  # noqa: E402

OUT = ROOT / "test" / "fixtures" / "flownet"
CKPT = TRAIN / "runs_fg" / "best.pt"
HDRI = TRAIN / "data" / "npy" / "abandoned_bakery.npy"
W, H, TW, TH = 1280, 720, 512, 288


def aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def frame(img, pan, disc_x):
    """1280x720 sRGB 8-bit: a crop of the photo at horizontal offset pan, and a disc at disc_x."""
    rgb = linear_to_srgb(torch.from_numpy(aces(img[:, 200:200 + H, pan:pan + W] * 0.8))).numpy()
    y, x = np.mgrid[0:H, 0:W]
    # The disc carries its own texture (another part of the photo) that moves with it.
    tex = img[:, 400:400 + H, 2400:2400 + W]
    sx = np.clip(x - disc_x + 640, 0, W - 1)
    disc_rgb = linear_to_srgb(torch.from_numpy(aces(tex[:, y, sx] * 1.5))).numpy()
    out = np.where((np.hypot(x - disc_x, y - 400) < 110)[None], disc_rgb, rgb)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)


def area_thumb(u8):
    """Area average to 512x288 over pixel ranges [floor(i*in/out), ceil((i+1)*in/out)), then 8-bit."""
    f = u8.astype(np.float64) / 255
    out = np.zeros((TH, TW, 3))
    for j in range(TH):
        y0, y1 = (j * H) // TH, -(-((j + 1) * H) // TH)
        for i in range(TW):
            x0, x1 = (i * W) // TW, -(-((i + 1) * W) // TW)
            out[j, i] = f[y0:y1, x0:x1].mean((0, 1))
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def main():
    img = torch.from_numpy(np.load(HDRI).astype(np.float32))[None]
    img = torch.nn.functional.interpolate(img, scale_factor=2, mode="bilinear", align_corners=False)[0].numpy()
    a = frame(img, pan=300, disc_x=330)
    b = frame(img, pan=324, disc_x=394)        # camera pans 24 px, the disc moves 64 px the other way
    ta, tb = area_thumb(a), area_thumb(b)
    net = FlowNet()
    net.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["net"])
    net.eval()
    for prm in net.parameters():               # the extension's weights are fp16: compare like with like
        prm.data = prm.data.half().float()
    t = lambda u8: torch.from_numpy(u8.astype(np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        out = net(t(ta), t(tb))[0].numpy().astype("<f4")             # (6, 72, 128)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, u8 in (("a.png", a), ("b.png", b), ("a_thumb.png", ta), ("b_thumb.png", tb)):
        Image.fromarray(u8).save(OUT / name)
    (OUT / "out.bin").write_bytes(out.tobytes())
    # Where the disc is in A (512-px units) and what it should move by, for the test's report.
    meta = {"frames": ["a.png", "b.png"], "thumbs": ["a_thumb.png", "b_thumb.png"], "out": "out.bin",
            "shape": [6, 72, 128], "disc_A": [330 * TW / W, 400 * TH / H], "disc_motion": [64 * TW / W, 0],
            "camera_motion": [-24 * TW / W, 0], "ckpt_step": int(torch.load(CKPT, map_location="cpu", weights_only=False)["step"])}
    (OUT / "fixture.json").write_text(json.dumps(meta, indent=1) + "\n")
    cx, cy = int(330 / W * 128), int(400 / H * 72)
    print(f"wrote {OUT}: disc flow A->B {out[0:2, cy, cx]}, background {out[0:2, 20, 100]}")


if __name__ == "__main__":
    main()
