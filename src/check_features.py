"""Checks features.pooled_features on a small random network.

    python src/check_features.py

The hooked features must equal the same quantity computed by an independent
path (model.features(), then the spatial mean), and passing them through each
head must give back the logits of the forward pass. Runs on the CPU in seconds.
Exit code 0 means every check passed.
"""
import sys

import numpy as np
import torch

from features import pooled_features
from model import MultiExitResNet18
from train import to_float

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


torch.manual_seed(0)
model = MultiExitResNet18(num_classes=2, stem="cifar", width=8).eval()
x = torch.randint(0, 256, (7, 3, 64, 32), dtype=torch.uint8)
feats, logits = pooled_features(model, x, batch_size=3)        # 3 batches: 3 + 3 + 1

check("one feature array per exit, widths 8/16/32/64",
      [f.shape for f in feats] == [(7, 8), (7, 16), (7, 32), (7, 64)], str([f.shape for f in feats]))
with torch.no_grad():
    ref = [model.features(to_float(x), k).mean(dim=(2, 3)).numpy() for k in range(4)]
    from_heads = np.stack([model.heads[k](torch.from_numpy(feats[k])).numpy() for k in range(4)], axis=1)
check("hooked features equal model.features() pooled over space",
      all(np.allclose(f, r, atol=1e-5) for f, r in zip(feats, ref)))
check("heads applied to the features reproduce the forward-pass logits",
      np.allclose(from_heads, logits, atol=1e-5), f"max diff {np.abs(from_heads - logits).max():.2e}")
check("hooks are removed afterwards", all(len(h._forward_pre_hooks) == 0 for h in model.heads))

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
