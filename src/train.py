"""Trains one multi-exit ResNet-18 on Dominoes and saves everything needed to
evaluate exit rules afterwards.

Run from anywhere:

    python src/train.py --config config/dominoes.yaml
    python src/train.py --config config/dominoes.yaml --p 0.99 --seed 1
    python src/train.py --config config/dominoes.yaml --p 0.9 --seed 0 --out-root runs/v2
    python src/train.py --config config/dominoes.yaml --seed 0 --out-root runs/v2 \
        --name dominoes_core-cifar_p0.95_seed0_dynamics --checkpoint-frac 0.1

Command-line values override the config file, so one config serves a whole
sweep over correlation strengths and seeds.

WHAT IT WRITES, in <out-root>/<run name>/   (out-root defaults to runs/)
    config.yaml       the exact settings used (after overrides)
    meta.json         schema v2 fields (see run_schema.py): p, seed, config
                      hashes, git commit, wall time, MACs per exit, provenance
    history.csv       one row per epoch: loss and validation accuracy per exit
    model.pt          the trained weights
    logits_train.npz  logits of all 4 exits on the training set (final weights,
                      eval mode), with y, a, g, idx, vehicle_id, digit_id
    logits_val.npz    the same for the validation set
    logits_test.npz   the same for the test set
    checkpoints/      only with --checkpoint-frac: weights at the start and at
                      every given fraction of training (for training dynamics)

The run folder must not already exist (or must be empty): train.py refuses to
write into a finished run, so an existing result can never be overwritten.
The options added after the first runs (--out-root, --checkpoint-frac, the
extra saved arrays) change only what is SAVED; the data, the model, the
optimiser and every random draw are exactly as before, so a run with the
same config reproduces the earlier runs.

The two logits files are the hand-off to evaluate.py. Every exit rule and every
threshold is computed from them, so no rule ever needs the network re-run.

HOW THE EXITS ARE TRAINED ("joint training")
    The network produces four predictions per image. Each one gets its own
    cross-entropy loss against the true label, and the losses are added with
    the weights in `train.exit_weights` (all 1 by default). One backward pass
    then updates the backbone and all four heads together. So the early layers
    are pushed to be useful both for their own early exit and for the layers
    above them. (The alternative, training the backbone alone and then fitting
    heads on top of it frozen, is a planned ablation, not what this does.)
"""

import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from common import git_state, pick_device, provenance, resolve, set_seed
from run_schema import SCHEMA_VERSION, config_hashes, write_meta, write_split
from compute import count_macs
from dominoes import Dominoes
from model import MultiExitResNet18


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def load_config(args):
    """Reads the YAML config and applies any command-line overrides."""
    with open(resolve(args.config)) as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.p is not None:
        cfg["data"]["p"] = args.p
    if args.core is not None:
        cfg["data"]["core"] = args.core
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.width is not None:
        cfg["model"]["width"] = args.width
    if args.n_per_class is not None:
        cfg["data"]["n_per_class"] = args.n_per_class
    if args.name is not None:
        cfg["name"] = args.name

    if not cfg.get("name"):
        d = cfg["data"]
        cfg["name"] = f"dominoes_core-{d['core']}_p{d['p']}_seed{cfg['seed']}"
    return cfg


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(cfg, split, device):
    """Builds one split and moves it, whole, onto the compute device.

    Dominoes is small (about 50 MB as bytes), so the entire split lives on the
    GPU and a batch is just a slice of it. That is much faster than a
    DataLoader, which would copy each batch from CPU memory every step.

    Which seed builds which split:
      * train uses the run's seed, so a different seed changes not only the
        weight initialisation and batch order but also which training examples
        are the minority ones and how the halves are paired. The spread across
        seeds therefore includes the variation from the data draw.
      * val and test always use data.eval_seed, so every run is scored on
        exactly the same images.
    The set of source images in each split never changes (see dominoes.py).
    """
    d = cfg["data"]
    is_train = split == "train"
    ds = Dominoes(
        root=str(resolve(d["root"])),
        split=split,
        p=d["p"] if is_train else 0.5,
        core=d["core"],
        seed=cfg["seed"] if is_train else d["eval_seed"],
        n_per_class=d.get("n_per_class") if is_train else None,
    )
    # vehicle_id / digit_id are only saved alongside the logits (never used in
    # training); building them draws no random numbers (see dominoes.py).
    return {"x": ds.x.to(device), "y": ds.y.to(device), "a": ds.a, "g": ds.g, "n": len(ds),
            "vehicle_id": ds.vehicle_id.numpy(), "digit_id": ds.digit_id.numpy()}


def to_float(x_uint8):
    """Bytes 0..255 -> floats 0..1 (the model does the remaining normalisation)."""
    return x_uint8.float() / 255.0


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def all_exit_logits(model, split, batch_size=500):
    """Logits of every exit for every image in a split: array (N, 4, classes)."""
    model.eval()
    out = [model(to_float(split["x"][i:i + batch_size])).float().cpu()
           for i in range(0, split["n"], batch_size)]
    return torch.cat(out).numpy()


def exit_accuracies(logits, y, g):
    """Per exit: overall accuracy, and the accuracy of its worst group."""
    pred = logits.argmax(axis=-1)                    # (N, 4)
    avg, worst = [], []
    for k in range(pred.shape[1]):
        correct = pred[:, k] == y
        avg.append(float(correct.mean()))
        worst.append(float(min(correct[g == grp].mean() for grp in np.unique(g))))
    return avg, worst


def checkpoint_epochs(epochs, frac):
    """Epochs after which to save intermediate weights, for training dynamics.

    frac = 0.1 with 30 epochs gives 0, 3, 6, ..., 30, where 0 means the weights
    before any training step. Epochs are rounded to whole numbers because the
    run only stops at epoch boundaries; repeats from rounding are dropped.
    frac <= 0 means no intermediate checkpoints (the old behaviour).
    """
    if frac <= 0:
        return []
    steps = int(round(1 / frac))
    return sorted({int(round(i * frac * epochs)) for i in range(steps + 1)})


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="YAML file, e.g. config/dominoes.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--p", type=float, help="training spurious correlation strength")
    parser.add_argument("--core", choices=["cifar", "mnist"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--width", type=int, help="64 = ResNet-18; smaller only for quick tests")
    parser.add_argument("--n-per-class", type=int, dest="n_per_class",
                        help="use fewer training images (quick tests only)")
    parser.add_argument("--name", help="run folder name (default: built from the settings)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--out-root", default="runs", dest="out_root",
                        help="folder that holds run folders (default: runs, as before)")
    parser.add_argument("--checkpoint-frac", type=float, default=0.0, dest="checkpoint_frac",
                        help="also save weights every this fraction of training, e.g. 0.1 (default: off)")
    args = parser.parse_args()

    wall_start = time.time()
    # Code version at LAUNCH: a long run should be traced to the code it
    # started with, not to whatever the working tree holds hours later.
    git_at_start = git_state()
    cfg = load_config(args)
    t = cfg["train"]
    device = pick_device(args.device)
    run_dir = resolve(args.out_root) / cfg["name"]
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists and is not empty; refusing to overwrite a run")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"run: {cfg['name']}   device: {device}")

    # Seed BEFORE building the model so the weight initialisation is reproducible.
    set_seed(cfg["seed"])

    train = load_split(cfg, "train", device)
    val = load_split(cfg, "val", device)
    test = load_split(cfg, "test", device)
    y_val, g_val = val["y"].cpu().numpy(), val["g"].numpy()
    print(f"train {train['n']}  groups {torch.bincount(train['g'], minlength=4).tolist()}"
          f"   val {val['n']}   test {test['n']}")

    model = MultiExitResNet18(num_classes=2, stem=cfg["model"]["stem"],
                              width=cfg["model"]["width"]).to(device)

    # Compute per exit depends only on the architecture and image size.
    macs = count_macs(model, tuple(train["x"].shape[1:]))
    print("MACs per exit (millions):", [round(c / 1e6, 1) for c in macs["cumulative"]],
          " as a fraction of the full network:", [round(f, 3) for f in macs["fraction"]])

    # SGD with momentum; weight decay is the usual L2 penalty on the weights.
    optimizer = torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"],
                                weight_decay=t["weight_decay"])
    # Cosine schedule: the learning rate glides from lr down to 0 over training,
    # one small step per batch.
    steps_per_epoch = train["n"] // t["batch_size"]   # the last partial batch is dropped
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, t["epochs"] * steps_per_epoch)
    exit_weights = torch.tensor(t["exit_weights"], dtype=torch.float32, device=device)

    # A separate generator for the batch order, so it is fixed by the seed alone.
    order_rng = torch.Generator().manual_seed(cfg["seed"])

    # Intermediate checkpoints (off by default). torch.save draws no random
    # numbers, so saving them leaves training exactly as it would be without.
    save_at = checkpoint_epochs(t["epochs"], args.checkpoint_frac)
    if save_at:
        (run_dir / "checkpoints").mkdir()
    if 0 in save_at:
        torch.save(model.state_dict(), run_dir / "checkpoints" / "epoch_000.pt")

    history_path = run_dir / "history.csv"
    fields = (["epoch", "seconds", "lr", "loss"] + [f"loss_exit{k}" for k in range(1, 5)]
              + [f"val_acc_exit{k}" for k in range(1, 5)] + [f"val_wga_exit{k}" for k in range(1, 5)])
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    for epoch in range(1, t["epochs"] + 1):
        model.train()
        start = time.time()
        order = torch.randperm(train["n"], generator=order_rng).to(device)
        loss_sum = torch.zeros(4, device=device)

        for step in range(steps_per_epoch):
            idx = order[step * t["batch_size"]:(step + 1) * t["batch_size"]]
            logits = model(to_float(train["x"][idx]))            # (batch, 4, 2)
            y = train["y"][idx]
            # One cross-entropy per exit, then a weighted sum.
            per_exit = torch.stack([F.cross_entropy(logits[:, k], y) for k in range(4)])
            loss = (exit_weights * per_exit).sum()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += per_exit.detach()

        per_exit_mean = (loss_sum / steps_per_epoch).tolist()
        avg, worst = exit_accuracies(all_exit_logits(model, val), y_val, g_val)
        row = ([epoch, round(time.time() - start, 1), scheduler.get_last_lr()[0],
                float(sum(w * l for w, l in zip(t["exit_weights"], per_exit_mean)))]
               + per_exit_mean + avg + worst)
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch:3d}/{t['epochs']}  {row[1]:6.1f}s  loss {row[3]:.4f}  "
              f"val acc/exit {' '.join(f'{v:.3f}' for v in avg)}  "
              f"val worst-group/exit {' '.join(f'{v:.3f}' for v in worst)}")
        if epoch in save_at:
            torch.save(model.state_dict(), run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt")

    # ---- save everything the evaluation needs ----
    torch.save(model.state_dict(), run_dir / "model.pt")
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_split(run_dir, name, all_exit_logits(model, split), split["y"].cpu().numpy(),
                    split["a"].numpy(), split["vehicle_id"], split["digit_id"])

    prov = provenance(device)
    full_hash, train_hash = config_hashes(cfg)
    write_meta(run_dir, {
        "schema_version": SCHEMA_VERSION,
        "name": cfg["name"],
        "dataset": "dominoes",
        "p": cfg["data"]["p"],
        "seed": cfg["seed"],
        "config_hash": full_hash,
        "train_config_hash": train_hash,
        "git_commit": git_at_start["commit"],
        "git_dirty": git_at_start["dirty"],
        "wall_time_s": round(time.time() - wall_start, 1),
        "num_exits": len(macs["fraction"]),
        "num_classes": 2,
        "exit_cost": macs["fraction"],
        "splits": ["train", "val", "test"],
        "checkpoint_epochs": save_at,
        "macs": macs,
        **{k: v for k, v in prov.items() if k not in ("commit", "dirty")},
    })
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
