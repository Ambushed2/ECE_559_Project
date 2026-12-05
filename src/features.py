"""Extracts the pooled features that feed each exit head, for every split.

    python src/features.py runs/v2/dominoes_core-cifar_p0.95_seed0
    python src/features.py runs/v2/<dynamics run> --checkpoint checkpoints/epoch_003.pt

WHY
---
The theory compares each exit's margin with how much VEHICLE evidence the
network has at that depth. That evidence is measured by a linear probe trained
on the same vector the exit head sees: the stage-k feature map averaged over
height and width (one number per channel; 64, 128, 256, 512 channels for exits
1-4). So the probe and the head have exactly the same input, and any
difference between them is about what they were trained to do (the head on the
correlated training set, the probe on balanced validation data), not about
what information they could access.

HOW
---
A forward pre-hook on each head (nn.Linear) records its input during an
ordinary forward pass, so no part of model.py is re-implemented here and the
features are, by construction, the ones the heads used. Nothing is trained:
eval mode (batch-norm running statistics) and torch.no_grad().

CHECK
-----
For the final weights (model.pt), the logits computed in the same pass must
match the run's saved logits_<split>.npz, and the labels and source ids must
match row for row. That ties every feature row to the right logits row. The
run is refused if they do not match. (Intermediate checkpoints have no saved
logits to compare with; their logits are saved alongside the features.)

OUTPUT (a new folder; run folders are never written)
    runs/v2_derived/<run name>/<checkpoint stem>/features_<split>.npz
        f0, f1, f2, f3   float32 (N, channels_k)  pooled input to head k
        logits           float32 (N, 4, 2)         from the same forward pass
        y, a, g, idx, vehicle_id, digit_id         as in the logits files
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from common import PROJECT, pick_device, resolve
from model import MultiExitResNet18
from run_schema import load_split as load_logits
import train as T

# NN_DERIVED lets run_all.sh regenerate everything into a fresh folder (the
# scripts refuse to overwrite); the default is the project's own folder.
DERIVED = Path(os.environ.get("NN_DERIVED", PROJECT / "runs" / "v2_derived"))
LOGIT_ATOL = 1e-3     # same tolerance as convert_runs.py


@torch.no_grad()
def pooled_features(model, x_uint8, batch_size=500):
    """Returns (features, logits) for a batch of uint8 images on any device.

    features: list with one float32 array (N, channels_k) per exit, the exact
              vector passed to heads[k].
    logits:   float32 array (N, K, C) from the same forward pass.
    """
    model.eval()
    k = len(model.heads)
    store = [[] for _ in range(k)]
    hooks = [model.heads[j].register_forward_pre_hook(
                 lambda mod, inp, j=j: store[j].append(inp[0].float().cpu()))
             for j in range(k)]
    try:
        logits = [model(T.to_float(x_uint8[i:i + batch_size])).float().cpu()
                  for i in range(0, len(x_uint8), batch_size)]
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(s).numpy() for s in store], torch.cat(logits).numpy()


def extract_run(run_dir, checkpoint=None, device=None, out_root=DERIVED):
    """Extracts features for train/val/test from one checkpoint of one run.

    checkpoint: path relative to run_dir; None means the final model.pt, which
    is verified against the saved logits. Returns the output folder.
    """
    run_dir = Path(run_dir)
    device = device or pick_device()
    with open(run_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    ckpt = run_dir / (checkpoint or "model.pt")
    out = Path(out_root) / run_dir.name / ckpt.stem
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; refusing to overwrite")

    model = MultiExitResNet18(num_classes=2, stem=cfg["model"]["stem"], width=cfg["model"]["width"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(device)

    results = {}
    for split in ("train", "val", "test"):
        s = T.load_split(cfg, split, device)
        feats, logits = pooled_features(model, s["x"])
        arrays = {"y": s["y"].cpu().numpy(), "a": s["a"].numpy(), "g": s["g"].numpy(),
                  "idx": np.arange(s["n"]), "vehicle_id": s["vehicle_id"], "digit_id": s["digit_id"]}
        if checkpoint is None:
            saved = load_logits(run_dir, split)
            for key in ("y", "a", "g", "vehicle_id", "digit_id"):
                if not np.array_equal(saved[key], arrays[key]):
                    raise ValueError(f"{split}: rebuilt {key} does not match the saved logits file")
            diff = float(np.abs(saved["logits"] - logits).max())
            if diff > LOGIT_ATOL:
                raise ValueError(f"{split}: recomputed logits differ from saved by {diff}")
            results[split] = {"n": s["n"], "max_abs_logit_diff": diff}
        results.setdefault(split, {"n": s["n"]})
        results[split]["feature_dims"] = [f.shape[1] for f in feats]
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"features_{split}.npz", logits=logits.astype(np.float32),
                            **{f"f{j}": f.astype(np.float32) for j, f in enumerate(feats)}, **arrays)
    (out / "extraction.json").write_text(json.dumps(
        {"run": str(run_dir), "checkpoint": str(ckpt), "device": str(device), "splits": results}, indent=2) + "\n")
    return out


def load_features(run_name, split, checkpoint="model", root=DERIVED):
    """Reads one features file as a dict of arrays; f0..f3 also as list 'f'."""
    with np.load(Path(root) / run_name / checkpoint / f"features_{split}.npz") as d:
        out = {k: d[k] for k in d.files}
    out["f"] = [out[f"f{j}"] for j in range(4)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--checkpoint", help="relative to the run folder; default: model.pt (verified)")
    parser.add_argument("--device")
    args = parser.parse_args()
    device = pick_device(args.device)
    for run in args.runs:
        print(extract_run(resolve(run), args.checkpoint, device))


if __name__ == "__main__":
    main()
