"""Parity fixture for the neural HDR engine (src/gpu/itm.js), from LiveGameEnhancer's PyTorch code.

For a few test frames (PNG, sRGB 8-bit) it records what PyTorch computes:
the 256x144 thumbnail (as a lossless PNG), the network's grid, and for sample
pixels the sliced + applied output (linear, 0..8) and the same mapped to a
4x display (compressRange + softClip). test/itm.html runs the WGSL version on
the same frames and compares.

  ../LiveGameEnhancer/training/.venv/bin/python tools/make_itm_fixture.py

Frames: two synthetic scenes and one Poly Haven HDR photo (CC0), exposed and
tone mapped with ACES the way LiveGameEnhancer's training data is made.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT.parent / "LiveGameEnhancer" / "training"
sys.path.insert(0, str(TRAIN))
from model import (GD, GH, GW, NC, PMAX, GridNet, apply_affine, guide, linear_to_srgb,  # noqa: E402
                   make_thumb, slice_grid, srgb_to_linear)

OUT = ROOT / "test" / "fixtures" / "itm"
DISPLAY_P = 4.0


def soft_clip(c, P):
    m = c.amax(0, keepdim=True)
    k = 0.8 * P
    m2 = k + (P - k) * torch.tanh((m - k) / (P - k))
    return torch.where(m <= k, c, c * m2 / m.clamp(min=1e-12))


def compress_range(c, P):
    m = c.amax(0, keepdim=True)
    m2 = 1 + (m - 1) * (max(P, 1) - 1) / (PMAX - 1)
    return torch.where(m <= 1, c, c * m2 / m.clamp(min=1e-12))


def to8(img):
    """(3,H,W) float sRGB -> uint8 HWC."""
    return (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


def scene_dark(W=701, H=395):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32) + 0.08
    img[..., 0] += 0.05 * x / W
    img[(x > 40) & (x < 160) & (y > 40) & (y < 160)] = (0.45, 0.42, 0.40)          # grey box
    img[(x > 200) & (x < 300) & (y > 60) & (y < 180)] = (0.91, 0.71, 0.60)         # skin tone
    for cx, cy, r, col in [(420, 120, 4, (1, 1, 1)), (560, 200, 30, (1, 1, 1)),
                           (150, 300, 12, (1.0, 0.55, 0.1)), (600, 330, 8, (0.2, 0.5, 1.0))]:
        d = np.hypot(x - cx, y - cy)
        img[d < r] = col
        glow = np.exp(-((d - r).clip(0) / (2 * r)) ** 2)[..., None] * 0.35
        img += glow * np.array(col, np.float32)
    img[(x > 330) & (x < 690) & (y > 260) & (y < 390)] = (0.78, 0.78, 0.80)       # light-grey wall
    img[(x > 470) & (x < 520) & (y > 290) & (y < 340)] = (1, 1, 1)                 # white object on it
    return np.clip(img, 0, 1)


def scene_bright(W=333, H=187):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    t = y / H
    img = np.stack([0.55 + 0.4 * t, 0.70 + 0.28 * t, 0.95 + 0.0 * t], -1)          # sky
    img[y > 0.6 * H] = (0.25, 0.32, 0.18)                                           # ground
    img[(x > 20) & (x < 120) & (y > 70) & (y < 160)] = (0.97, 0.97, 0.97)          # white page
    d = np.hypot(x - 260, y - 40)
    img[d < 14] = (1, 0.98, 0.9)                                                    # sun
    img[(x > 180) & (x < 320) & (y > 140) & (y < 180)] = (0.85, 0.1, 0.1)          # red sign
    rng = np.random.default_rng(5)
    img += rng.normal(0, 0.015, img.shape).astype(np.float32)                       # grain
    return np.clip(img, 0, 1)


def scene_photo(W=640, H=360):
    hdr = torch.from_numpy(np.load(TRAIN / "data" / "npy" / "abandoned_bakery.npy").astype(np.float32))
    _, h, w = hdr.shape
    cw = int(h * 16 / 9)
    x0 = (w - cw) // 2
    hdr = hdr[:, :, x0:x0 + cw][None]
    hdr = torch.nn.functional.interpolate(hdr, size=(H, W), mode="area")
    L = (hdr * torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1).clamp(min=1e-5)
    hdr = hdr * (0.18 / torch.exp(torch.log(L).mean()))
    x = hdr * 0.8
    sdr = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)                  # ACES fit
    return linear_to_srgb(sdr)[0].permute(1, 2, 0).numpy()


def main():
    ck = torch.load(TRAIN / "runs_v2" / "best.pt", map_location="cpu", weights_only=False)
    net = GridNet().eval()
    net.load_state_dict(ck["net"])
    net16 = GridNet().eval()
    net16.load_state_dict({k: v.half().float() for k, v in ck["net"].items()})

    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, arr in [("dark", scene_dark()), ("bright", scene_bright()), ("photo", scene_photo()),
                      ("tiny", scene_bright(200, 113))]:
        u8 = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(u8).save(OUT / f"{name}.png", optimize=True)
        srgb = torch.from_numpy(u8).permute(2, 0, 1).float()[None] / 255
        _, _, H, W = srgb.shape
        with torch.no_grad():
            thumb = make_thumb(srgb)
            grid = net(thumb)
            grid16 = net16(thumb)
            A = slice_grid(grid, guide(srgb))
            out = apply_affine(A, srgb_to_linear(srgb))[0]
        Image.fromarray(to8(thumb[0])).save(OUT / f"{name}_thumb.png")

        rng = np.random.default_rng(11)
        pts = [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)]
        pts += [(int(a), int(b)) for a, b in zip(rng.integers(0, W, 300), rng.integers(0, H, 300))]
        # Plus the brightest pixels, where the network does the most.
        g = guide(srgb)[0, 0].flatten()
        for i in torch.topk(g, 60).indices.tolist()[::3]:
            pts.append((i % W, i // W))
        px = []
        for x, y in pts:
            o = out[:, y, x]
            d = soft_clip(compress_range(o[:, None, None], DISPLAY_P), DISPLAY_P)[:, 0, 0]
            px.append({"x": x, "y": y, "srgb": u8[y, x].tolist(), "out": o.tolist(), "display": d.tolist()})
        cases.append({
            "name": name, "w": W, "h": H,
            "grid": [round(v, 7) for v in grid[0].flatten().tolist()],   # (96, 9, 16), channel c*8+z
            "grid_fp16_weights_maxdiff": float((grid - grid16).abs().max()),
            "out_max": float(out.max()),
            "pixels": px,
        })
        print(f"{name}: {W}x{H}, grid range {grid.min():.3f}..{grid.max():.3f}, out max {out.max():.2f}, "
              f"fp16-weight grid diff {cases[-1]['grid_fp16_weights_maxdiff']:.2e}")

    (OUT / "fixture.json").write_text(json.dumps({
        "displayP": DISPLAY_P, "pmax": PMAX, "grid": [NC * GD, GH, GW], "cases": cases,
    }))
    print(f"wrote {OUT}/fixture.json")


if __name__ == "__main__":
    main()
