"""Export LiveGameEnhancer's trained FlowNet (frame-generation motion network) for the extension.

Writes models/flownet/flownet.bin (all weights and biases, little-endian fp16,
PyTorch layout [out][in][kh][kw]) and models/flownet/flownet.json (the layers,
where each one's numbers are in the .bin, and the cost-volume radii).
src/gpu/flownet.js reads both and wires the layers up by name, following
FlowNet.forward in LiveGameEnhancer's training/framegen/flownet.py.

Run with LiveGameEnhancer's venv (it has torch), from anywhere:

  ../LiveGameEnhancer/training/.venv/bin/python tools/export_flownet_weights.py \
      [--ckpt ../LiveGameEnhancer/training/runs_fg/best.pt]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT.parent / "LiveGameEnhancer" / "training" / "runs_fg" / "best.pt"
OUT = ROOT / "models" / "flownet"

# (short name, state_dict prefix, stride, ReLU after). All 3x3, padding 1.
LAYERS = [
    ("e1a", "enc.e1.0.0", 2, True), ("e1b", "enc.e1.1.0", 1, True),
    ("e2a", "enc.e2.0.0", 2, True), ("e2b", "enc.e2.1.0", 1, True),
    ("e3a", "enc.e3.0.0", 2, True), ("e3b", "enc.e3.1.0", 1, True),
    ("e4a", "enc.e4.0.0", 2, True), ("e4b", "enc.e4.1.0", 1, True),
    ("d4a", "d4.0.0", 1, True), ("d4b", "d4.1.0", 1, True), ("d4c", "d4.2.0", 1, True), ("h4", "h4", 1, False),
    ("d3a", "d3.0.0", 1, True), ("d3b", "d3.1.0", 1, True), ("h3", "h3", 1, False),
    ("d2a", "d2.0.0", 1, True), ("d2b", "d2.1.0", 1, True), ("h2", "h2", 1, False),
]
# Cost-volume radius per level (1/16, 1/8, 1/4 of the 512x288 input).
RADII = {"l4": 4, "l3": 4, "l2": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["net"]

    chunks, layers, off = [], [], 0
    for name, key, stride, relu in LAYERS:
        w = sd[f"{key}.weight"].float().numpy()
        b = sd[f"{key}.bias"].float().numpy()
        o, i, kh, kw = w.shape
        layers.append({"name": name, "cout": o, "cin": i, "k": kh, "stride": stride, "pad": kh // 2,
                       "relu": relu, "w": off, "b": off + w.size})
        chunks += [w.reshape(-1), b.reshape(-1)]
        off += w.size + b.size
    used = {f"{k}.{p}" for _, k, *_ in LAYERS for p in ("weight", "bias")}
    extra = set(sd) - used
    if extra:
        raise SystemExit(f"checkpoint has parameters this exporter doesn't know: {sorted(extra)}")
    # The cost volumes' sizes follow from the decoder inputs; check they match RADII.
    cin = {l["name"]: l["cin"] for l in layers}
    sq = lambda r: (2 * r + 1) ** 2
    assert cin["d4a"] == sq(RADII["l4"]) + 2 * 64, cin["d4a"]
    assert cin["d3a"] == 64 + 4 + sq(RADII["l3"]) + 2 * 48, cin["d3a"]
    assert cin["d2a"] == 48 + 4 + sq(RADII["l2"]) + 2 * 32, cin["d2a"]

    flat = np.concatenate(chunks).astype("<f2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "flownet.bin").write_bytes(flat.tobytes())
    val = ck.get("val", {})
    manifest = {
        "model": "LiveGameEnhancer FlowNet (bidirectional motion + occlusion, cost volumes, no warping)",
        "source": f"LiveGameEnhancer training/{args.ckpt.parent.name}/{args.ckpt.name}",
        "step": int(ck.get("step", 0)),
        "val": {k: round(float(v), 4) for k, v in val.items()} if isinstance(val, dict) else None,
        "dtype": "float16-le",
        "count": int(flat.size),
        "input": [512, 288],
        "output": {"w": 128, "h": 72, "channels": "flow A->B xy, flow B->A xy (512-px units), occlusion logits A, B"},
        "radii": RADII,
        "layers": layers,
    }
    (OUT / "flownet.json").write_text(json.dumps(manifest, indent=1) + "\n")
    err = np.abs(flat.astype(np.float32) - np.concatenate(chunks)).max()
    print(f"wrote {OUT}/flownet.bin ({flat.nbytes} bytes, {flat.size} params, max fp16 rounding {err:.2e})")


if __name__ == "__main__":
    main()
