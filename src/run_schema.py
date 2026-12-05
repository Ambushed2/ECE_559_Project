"""The one on-disk format that every run uses (schema version 2).

WHY THIS EXISTS
---------------
Every analysis (features.py, probes.py, theory.py, analysis.py, the figure
scripts) reads runs made at different times: the original p = 0.95 runs
(converted), the new p sweep, and the training-dynamics run. If each saved its
outputs slightly differently, every analysis would need a branch per source,
and a mismatch (say, a group id defined differently) could pass silently. So
all runs are written through `write_split` / `write_meta` and checked by
`validate_run`, and analyses only ever read this format.

Version history: v1 (runs/v1/) had no source-image ids and no config hash.
v2 (runs/v2/) adds both, plus git commit and wall time. v1 folders are left
as they are; nothing reads them.

THE FORMAT
----------
runs/v2/<run name>/
    meta.json           see META_REQUIRED below
    config.yaml         the exact training settings
    model.pt            the final weights (state_dict)
    history.csv         per-epoch training log
    checkpoints/        optional: intermediate weights (dynamics run only)
    logits_train.npz    one file per split, each holding:
    logits_val.npz          logits      float32 (N, K, C)  every exit's class scores
    logits_test.npz         y           int64   (N,)  true label (the vehicle class)
                            a           int64   (N,)  spurious attribute (the digit class)
                            g           int64   (N,)  group, ALWAYS 2*y + a
                            idx         int64   (N,)  row position in the rebuilt split
                            vehicle_id  int64   (N,)  CIFAR-10 source image index
                            digit_id    int64   (N,)  MNIST source image index

Group convention: g = 2*y + a, so g0 and g3 are the majority groups (digit
agrees with label) and g1 and g2 the minority groups.

idx: Dominoes is rebuilt deterministically from (split, p, seed), so idx is
0..N-1; saving it makes explicit that row i of every logits file and of every
feature file extracted later is the same input.

vehicle_id / digit_id: index of the source image in the torchvision train set
(train and val splits) or test set (test split); see dominoes.make_dominoes.
They make it possible to check, e.g., that val and test use the same images in
every run, and to trace any input back to its two source images.

Train logits are those of the FINAL weights in eval mode (batch-norm running
statistics), not the logits seen during training.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 2
SPLITS = ("train", "val", "test")
ARRAY_KEYS = ("logits", "y", "a", "g", "idx", "vehicle_id", "digit_id")

# Every meta.json must have these keys. A value may be null where it is not
# known (e.g. wall time of a run converted from an older format), but the key
# must be present, so a missing field is an error rather than a silent default.
META_REQUIRED = (
    "schema_version",
    "name",
    "dataset",          # "dominoes"
    "p",                # training spurious-correlation strength (val/test are always 0.5)
    "seed",             # training seed
    "config_hash",      # sha256 of the full config (see config_hashes)
    "train_config_hash",  # sha256 of the config minus name, seed and p
    "git_commit",       # code version that produced the run (null if unknown)
    "git_dirty",        # true if the code had uncommitted edits
    "wall_time_s",      # total seconds for the run, start to finish
    "num_exits",
    "num_classes",
    "exit_cost",        # cost of leaving at each exit, as a fraction of the full network
    "splits",           # which logits_<split>.npz files exist
)


def config_hashes(cfg):
    """Two sha256 hashes of a run config (a nested dict).

    config_hash        covers everything, so two runs share it only if their
                       settings are identical.
    train_config_hash  leaves out what a sweep is meant to vary (name, seed and
                       data.p). Every run in the project must share this one;
                       that is how "every run uses the exact config of the
                       existing p = 0.95 runs" is checked mechanically.
    The dict is serialised with sorted keys, so key order does not matter.
    """
    def h(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

    stripped = json.loads(json.dumps(cfg))          # deep copy
    stripped.pop("name", None)
    stripped.pop("seed", None)
    stripped.get("data", {}).pop("p", None)
    return h(cfg), h(stripped)


def split_path(run_dir, split):
    return Path(run_dir) / f"logits_{split}.npz"


def write_split(run_dir, split, logits, y, a, vehicle_id, digit_id, idx=None):
    """Saves one split's logits in the schema.

    g is computed here from y and a, never passed in, so it cannot disagree
    with the convention. idx defaults to 0..N-1.
    """
    logits = np.asarray(logits, dtype=np.float32)
    y, a = np.asarray(y, dtype=np.int64), np.asarray(a, dtype=np.int64)
    vehicle_id = np.asarray(vehicle_id, dtype=np.int64)
    digit_id = np.asarray(digit_id, dtype=np.int64)
    n = len(y)
    idx = np.arange(n, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    if logits.ndim != 3 or logits.shape[0] != n or any(len(v) != n for v in (a, idx, vehicle_id, digit_id)):
        raise ValueError(f"shape mismatch: logits {logits.shape}, y {y.shape}, a {a.shape}, "
                         f"idx {idx.shape}, vehicle_id {vehicle_id.shape}, digit_id {digit_id.shape}")
    np.savez_compressed(split_path(run_dir, split), logits=logits, y=y, a=a, g=2 * y + a, idx=idx,
                        vehicle_id=vehicle_id, digit_id=digit_id)


def write_meta(run_dir, meta):
    """Writes meta.json after checking the required keys are present."""
    missing = [k for k in META_REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"meta.json is missing required keys: {missing}")
    Path(run_dir, "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_split(run_dir, split):
    """Reads one split as a dict of numpy arrays (the keys in ARRAY_KEYS)."""
    with np.load(split_path(run_dir, split)) as d:
        return {k: d[k] for k in d.files}


def validate_run(run_dir):
    """Checks that a run folder follows the schema. Returns a list of problems
    (empty when the run is valid), so a caller can print all of them at once
    instead of stopping at the first.
    """
    run_dir = Path(run_dir)
    problems = []
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        return [f"{run_dir}: no meta.json"]
    meta = json.loads(meta_path.read_text())
    problems += [f"meta.json missing '{k}'" for k in META_REQUIRED if k not in meta]
    if meta.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version is {meta.get('schema_version')}, expected {SCHEMA_VERSION}")
    if not (run_dir / "model.pt").exists():
        problems.append("no model.pt")

    k, c = meta.get("num_exits"), meta.get("num_classes")
    for split in meta.get("splits", []):
        path = split_path(run_dir, split)
        if not path.exists():
            problems.append(f"{path.name} listed in meta but missing")
            continue
        d = load_split(run_dir, split)
        if set(d) != set(ARRAY_KEYS):
            problems.append(f"{path.name}: keys {sorted(d)}, expected {sorted(ARRAY_KEYS)}")
            continue
        n = len(d["y"])
        if d["logits"].dtype != np.float32 or d["logits"].shape != (n, k, c):
            problems.append(f"{path.name}: logits {d['logits'].dtype} {d['logits'].shape}, expected float32 {(n, k, c)}")
        for key in ARRAY_KEYS[1:]:
            if d[key].dtype != np.int64 or d[key].shape != (n,):
                problems.append(f"{path.name}: {key} {d[key].dtype} {d[key].shape}, expected int64 ({n},)")
        if not np.array_equal(d["g"], 2 * d["y"] + d["a"]):
            problems.append(f"{path.name}: g != 2*y + a")
        for key in ("idx", "vehicle_id", "digit_id"):
            if len(np.unique(d[key])) != n:
                problems.append(f"{path.name}: {key} has repeats")
        if not np.isfinite(d["logits"]).all():
            problems.append(f"{path.name}: non-finite logits")
    return problems
