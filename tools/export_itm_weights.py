"""Export LiveGameEnhancer's trained grid network (GridNet) for the extension.

Writes models/itm/itm_grid.bin (all weights and biases, little-endian fp16,
PyTorch layout [out][in][kh][kw]) and models/itm/itm_grid.json (the layers and
where each one's numbers are in the .bin). src/gpu/itm.js reads both.

Run with LiveGameEnhancer's venv (it has torch), from anywhere:

  ../LiveGameEnhancer/training/.venv/bin/python tools/export_itm_weights.py \
      [--ckpt ../LiveGameEnhancer/training/runs_v2/best.pt] [--version v2]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT.parent / "LiveGameEnhancer" / "training" / "runs_v2" / "best.pt"
OUT = ROOT / "models" / "itm"

# (state_dict prefix, stride, ReLU after, role). Order = evaluation order;
# itm.js wires them up by role (see GridNet in LiveGameEnhancer training/model.py).
LAYERS = [
    ("down.0", 2, True, "down"),
    ("down.2", 2, True, "down"),
    ("down.4", 2, True, "down"),
    ("down.6", 2, True, "down"),
    ("local.0", 1, True, "local"),
    ("local.2", 1, False, "local"),
    ("glob_conv.0", 2, True, "glob_conv"),
    ("glob_conv.2", 2, True, "glob_conv"),
    ("glob_fc.0", 1, True, "glob_fc"),
    ("glob_fc.2", 1, False, "glob_fc"),
    ("head", 1, False, "head"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--version", default="v2", help="model version named in the manifest")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["net"]

    chunks, layers, off = [], [], 0
    for name, stride, relu, role in LAYERS:
        w = sd[f"{name}.weight"].float().numpy()
        b = sd[f"{name}.bias"].float().numpy()
        o, i, kh, kw = w.shape
        layers.append({
            "name": name, "role": role, "cout": o, "cin": i, "k": kh, "stride": stride,
            "pad": kh // 2, "relu": relu, "w": off, "b": off + w.size,
        })
        chunks += [w.reshape(-1), b.reshape(-1)]
        off += w.size + b.size
    used = {f"{n}.{p}" for n, *_ in LAYERS for p in ("weight", "bias")}
    extra = set(sd) - used
    if extra:
        raise SystemExit(f"checkpoint has parameters this exporter doesn't know: {sorted(extra)}")

    flat = np.concatenate(chunks).astype("<f2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "itm_grid.bin").write_bytes(flat.tobytes())
    manifest = {
        "model": "LiveGameEnhancer GridNet (HDRNet-style bilateral grid, 3x4 affine per cell)",
        "source": f"LiveGameEnhancer model {args.version} (training/{args.ckpt.parent.name}/{args.ckpt.name})",
        "step": int(ck.get("step", 0)),
        "val_log_l1": float(ck["val"]) if "val" in ck else None,
        "dtype": "float16-le",
        "count": int(flat.size),
        "thumb": [256, 144],
        "grid": {"w": 16, "h": 9, "d": 8, "coeffs": 12, "channel": "c*8 + z"},
        "pmax": 8.0,
        "layers": layers,
    }
    (OUT / "itm_grid.json").write_text(json.dumps(manifest, indent=1) + "\n")
    err = np.abs(flat.astype(np.float32) - np.concatenate(chunks)).max()
    print(f"wrote {OUT}/itm_grid.bin ({flat.nbytes} bytes, {flat.size} params, max fp16 rounding {err:.2e})")


if __name__ == "__main__":
    main()
