"""Checks run_schema.py on a tiny synthetic run whose answers are known.

    python src/check_run_schema.py

Exit code 0 means every check passed. Writes only to a temporary folder.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import run_schema as S

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def good_meta():
    return {"schema_version": S.SCHEMA_VERSION, "name": "toy", "dataset": "dominoes", "p": 0.95,
            "seed": 0, "config_hash": "x", "train_config_hash": "y", "git_commit": None,
            "git_dirty": None, "wall_time_s": None, "num_exits": 4, "num_classes": 2,
            "exit_cost": [0.25, 0.5, 0.75, 1.0], "splits": ["val"]}


rng = np.random.default_rng(0)
y = np.array([0, 0, 1, 1, 0, 1])
a = np.array([0, 1, 0, 1, 1, 0])
vid = np.array([10, 11, 12, 13, 14, 15])
did = np.array([20, 21, 22, 23, 24, 25])
logits = rng.normal(size=(6, 4, 2))

with tempfile.TemporaryDirectory() as tmp:
    run = Path(tmp)
    (run / "model.pt").write_bytes(b"")              # presence is all validate_run checks

    S.write_split(run, "val", logits, y, a, vid, did)
    d = S.load_split(run, "val")
    check("g is 2*y + a", np.array_equal(d["g"], [0, 1, 2, 3, 1, 2]), str(d["g"].tolist()))
    check("idx defaults to 0..N-1", np.array_equal(d["idx"], np.arange(6)))
    check("source ids are stored", np.array_equal(d["vehicle_id"], vid) and np.array_equal(d["digit_id"], did))
    check("dtypes are float32 / int64",
          d["logits"].dtype == np.float32 and all(d[k].dtype == np.int64 for k in S.ARRAY_KEYS[1:]))

    S.write_meta(run, good_meta())
    check("a correct run validates with no problems", S.validate_run(run) == [], str(S.validate_run(run)))

    bad = good_meta()
    del bad["config_hash"]
    try:
        S.write_meta(run, bad)
        check("write_meta rejects missing keys", False)
    except ValueError:
        check("write_meta rejects missing keys", True)

    # a hand-corrupted file: wrong g, repeated idx, repeated vehicle_id
    np.savez_compressed(S.split_path(run, "val"), logits=logits.astype(np.float32), y=y, a=a,
                        g=y + a, idx=np.zeros(6, dtype=np.int64), vehicle_id=np.zeros(6, dtype=np.int64),
                        digit_id=did)
    probs = S.validate_run(run)
    check("validate_run catches g != 2*y + a", any("g != 2*y + a" in p for p in probs), str(probs))
    check("validate_run catches repeated idx", any("idx has repeats" in p for p in probs))
    check("validate_run catches a repeated vehicle_id", any("vehicle_id has repeats" in p for p in probs))

    meta = good_meta()
    meta["splits"] = ["val", "test"]
    (run / "meta.json").write_text(json.dumps(meta))
    check("validate_run catches a missing split file",
          any("logits_test.npz listed in meta but missing" in p for p in S.validate_run(run)))

    try:
        S.write_split(run, "val", logits[:5], y, a, vid, did)
        check("write_split rejects mismatched shapes", False)
    except ValueError:
        check("write_split rejects mismatched shapes", True)

# ---- config hashes ----
cfg = {"name": "r", "seed": 0, "data": {"p": 0.95, "core": "cifar"}, "train": {"lr": 0.05, "epochs": 30}}
reordered = {"train": {"epochs": 30, "lr": 0.05}, "data": {"core": "cifar", "p": 0.95}, "seed": 0, "name": "r"}
full, tr = S.config_hashes(cfg)
check("hashes ignore key order", S.config_hashes(reordered) == (full, tr))
other = json.loads(json.dumps(cfg)); other.update(name="s", seed=2); other["data"]["p"] = 0.99
check("train hash ignores name, seed and p; full hash does not",
      S.config_hashes(other)[1] == tr and S.config_hashes(other)[0] != full)
lr = json.loads(json.dumps(cfg)); lr["train"]["lr"] = 0.1
check("train hash changes when a hyperparameter changes", S.config_hashes(lr)[1] != tr)
check("config_hashes does not modify its input", cfg["data"]["p"] == 0.95 and cfg["name"] == "r")

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
