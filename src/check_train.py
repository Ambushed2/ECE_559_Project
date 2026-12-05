"""Checks the additions to train.py.

    python src/check_train.py                       # unit checks only (instant)
    python src/check_train.py --ref-repo <folder>   # plus the regression check

Unit checks: checkpoint_epochs returns the intended epochs.

Regression check (--ref-repo): <folder> is a copy of the project at an older
commit, with data/ available inside it. The SAME tiny training job (1 epoch,
width 8, 50 images per class, on the CPU, where arithmetic is deterministic) is
run with the old train.py and with the current one, in separate temporary
folders, and the results must be identical: final weights bit-for-bit, val and
test logits bit-for-bit, and the same training losses. This is the evidence
that the options added to train.py changed only what is saved, not training.
Exit code 0 means every check passed.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import PROJECT
from train import checkpoint_epochs

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# ---- unit checks ----
check("frac 0.1 over 30 epochs -> 0, 3, ..., 30", checkpoint_epochs(30, 0.1) == list(range(0, 31, 3)))
check("frac 0 -> no checkpoints (old behaviour)", checkpoint_epochs(30, 0.0) == [])
e = checkpoint_epochs(7, 0.1)
check("rounding: sorted, unique, starts at 0, ends at the last epoch",
      e == sorted(set(e)) and e[0] == 0 and e[-1] == 7, str(e))

# ---- regression check ----
parser = argparse.ArgumentParser()
parser.add_argument("--ref-repo", help="project copy at an older commit (with data/ inside)")
args = parser.parse_args()

if args.ref_repo:
    tiny = ["--config", "config/dominoes.yaml", "--epochs", "1", "--width", "8",
            "--n-per-class", "50", "--device", "cpu", "--name", "tiny"]
    ref = Path(args.ref_repo)
    with tempfile.TemporaryDirectory() as tmp:
        # Old train.py always writes to <its project>/runs/<name>.
        subprocess.run([sys.executable, str(ref / "src/train.py"), *tiny], cwd=ref, check=True,
                       capture_output=True)
        old = ref / "runs" / "tiny"
        subprocess.run([sys.executable, str(PROJECT / "src/train.py"), *tiny, "--out-root", tmp],
                       cwd=PROJECT, check=True, capture_output=True)
        new = Path(tmp) / "tiny"

        w_old = torch.load(old / "model.pt")
        w_new = torch.load(new / "model.pt")
        check("final weights identical",
              w_old.keys() == w_new.keys() and all(torch.equal(w_old[k], w_new[k]) for k in w_old))
        for split in ("val", "test"):
            lo, ln = np.load(old / f"logits_{split}.npz"), np.load(new / f"logits_{split}.npz")
            check(f"{split} logits, y, a, g identical",
                  all(np.array_equal(lo[k], ln[k]) for k in ("logits", "y", "a", "g")))
        ho, hn = pd.read_csv(old / "history.csv"), pd.read_csv(new / "history.csv")
        cols = [c for c in ho.columns if c != "seconds"]
        check("training history identical (except timing)", ho[cols].equals(hn[cols]))
        check("new run also saved train logits", (new / "logits_train.npz").exists())

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
