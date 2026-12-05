"""Checks dominoes.py against the raw CIFAR-10 and MNIST images.

Run from the folder that holds dominoes.py and data/:   python check_dominoes.py

It re-reads the source images itself (it does not reuse dominoes.py's loaders)
and looks up every half of every Dominoes image by its exact bytes. Takes about
a minute. Exit code 0 means every check passed.
"""
import hashlib
import sys
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

import dominoes as D

ROOT = "data"
SPLITS = ("train", "val", "test")
fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def h(arr):
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


# ---------------- raw sources, read independently of dominoes.py ----------------
def cifar_table(train):
    ds = datasets.CIFAR10(ROOT, train=train, download=True)
    t = np.array(ds.targets)
    names = (ds.classes[1], ds.classes[9])
    return names, {h(img): b for b, c in enumerate((1, 9)) for img in ds.data[t == c]}


def mnist_table(train):
    ds = datasets.MNIST(ROOT, train=train, download=True)
    x, t = ds.data.numpy(), ds.targets.numpy()
    table = {}
    for b, d in enumerate((0, 1)):
        xd = x[t == d]
        canvas = np.zeros((len(xd), 32, 32, 3), np.uint8)
        canvas[:, 2:30, 2:30, :] = xd[..., None]       # pad by hand, 3 equal channels
        for img in canvas:
            table[h(img)] = b
    return table


names, C_TRAIN = cifar_table(True)
_, C_TEST = cifar_table(False)
M_TRAIN, M_TEST = mnist_table(True), mnist_table(False)

check("CIFAR classes 1 and 9 are automobile and truck", names == ("automobile", "truck"), str(names))
check("source images are all distinct (lookup by bytes is unambiguous)",
      (len(C_TRAIN), len(C_TEST), len(M_TRAIN), len(M_TEST)) == (10000, 2000, 12665, 2115),
      f"{len(C_TRAIN)}, {len(C_TEST)}, {len(M_TRAIN)}, {len(M_TEST)}")
check("CIFAR train and test portions share no image", not set(C_TRAIN) & set(C_TEST))
check("MNIST train and test portions share no image", not set(M_TRAIN) & set(M_TEST))

EXPECTED_N = {"train": 4000, "val": 1000, "test": 980}     # per class
used = {s: {"top": set(), "bottom": set()} for s in SPLITS}  # every image seen, per split


def halves(ds):
    x = ds.x.numpy()                                   # (N, 3, 64, 32)
    top = x[:, :, :32, :].transpose(0, 2, 3, 1)
    bottom = x[:, :, 32:, :].transpose(0, 2, 3, 1)
    return [h(im) for im in top], [h(im) for im in bottom]


def verify(split, p, core, seed):
    label = f"{split:5s} p={p} core={core} seed={seed}"
    ds = D.Dominoes(ROOT, split=split, p=p, core=core, seed=seed)
    y, a, g = ds.y.numpy(), ds.a.numpy(), ds.g.numpy()
    N, n = len(ds), EXPECTED_N[split]
    ok = True

    def sub(cond):
        nonlocal ok
        ok = ok and bool(cond)
        return bool(cond)

    sub(tuple(ds.x.shape) == (N, 3, 64, 32) and ds.x.dtype == torch.uint8)
    sub(N == 2 * n and np.bincount(y, minlength=2).tolist() == [n, n])
    sub(np.array_equal(g, 2 * y + a))

    k = int(round(p * n))
    got = np.bincount(g, minlength=4).tolist()
    sub(got == [k, n - k, n - k, k])

    # top must be the MNIST digit, bottom the CIFAR class, from the right portion
    top_h, bot_h = halves(ds)
    M, C = (M_TEST, C_TEST) if split == "test" else (M_TRAIN, C_TRAIN)
    top_cls, bot_cls = (a, y) if core == "cifar" else (y, a)
    sub(all(M.get(t) == int(c) for t, c in zip(top_h, top_cls)))
    sub(all(C.get(b) == int(c) for b, c in zip(bot_h, bot_cls)))

    # no image used twice inside a split
    sub(len(set(top_h)) == N and len(set(bot_h)) == N)

    used[split]["top"].update(top_h)
    used[split]["bottom"].update(bot_h)
    check(label, ok, f"N={N} groups={got}")
    return ds, set(top_h), set(bot_h)


core_sets = {}
for core in ("cifar", "mnist"):
    for seed in (0, 1, 2):
        for p in (0.9, 0.95, 0.99, 1.0):
            _, t, b = verify("train", p, core, seed)
            core_sets.setdefault(core, []).append(b if core == "cifar" else t)
        verify("val", 0.5, core, seed)
        verify("test", 0.5, core, seed)

for core, sets in core_sets.items():
    check(f"core={core}: the same core images are used for every seed and every p",
          all(s == sets[0] for s in sets))

# The three splits must not share a single source image, over everything built above.
for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
    shared = sum(len(used[s1][half] & used[s2][half]) for half in ("top", "bottom"))
    check(f"{s1} and {s2} share no source image", shared == 0, f"{shared} shared")
for s in SPLITS:
    print(f"   {s}: distinct MNIST images seen {len(used[s]['top'])}, CIFAR images seen {len(used[s]['bottom'])}")

# MNIST half formatting
tr = D.Dominoes(ROOT, split="train", p=0.95)
t = tr.x[:, :, :32, :]
check("MNIST half: the 3 channels are identical", bool((t[:, 0] == t[:, 1]).all() and (t[:, 1] == t[:, 2]).all()))
border = t[:, :, :2].sum() + t[:, :, 30:].sum() + t[:, :, :, :2].sum() + t[:, :, :, 30:].sum()
check("MNIST half: the 2-pixel border is black", int(border) == 0)

# determinism
a1 = D.make_dominoes(ROOT, "train", 0.95, "cifar", 0)
a2 = D.make_dominoes(ROOT, "train", 0.95, "cifar", 0)
a3 = D.make_dominoes(ROOT, "train", 0.95, "cifar", 1)
check("same seed gives identical arrays", all(np.array_equal(u, v) for u, v in zip(a1, a2)))
check("a different seed gives a different pairing", not np.array_equal(a1[0], a3[0]))

# defaults and argument checking
check("val and test default to p=0.5",
      D.Dominoes(ROOT, split="val").group_counts() == [500] * 4
      and D.Dominoes(ROOT, split="test").group_counts() == [490] * 4)


def raises(**kw):
    try:
        D.make_dominoes(ROOT, **kw)
    except ValueError:
        return True
    return False


check("train without p is refused", raises(split="train"))
check("unknown split / core / out-of-range p / too-large n_per_class are refused",
      raises(split="valid", p=0.5) and raises(split="train", p=0.9, core="top")
      and raises(split="train", p=1.5) and raises(split="train", p=0.9, n_per_class=4001))
small = D.Dominoes(ROOT, split="train", p=0.9, n_per_class=100)
check("n_per_class=100 gives 200 examples, groups [90, 10, 10, 90]",
      len(small) == 200 and small.group_counts() == [90, 10, 10, 90])

# what a training loop receives
xi, yi, ai, gi = tr[0]
check("one item: float32 image in [0, 1], shape (3, 64, 32)",
      xi.dtype == torch.float32 and tuple(xi.shape) == (3, 64, 32) and 0 <= float(xi.min()) and float(xi.max()) <= 1)
xb, yb, ab, gb = next(iter(DataLoader(tr, batch_size=64, shuffle=True)))
check("one batch: x (64, 3, 64, 32); y, a, g (64,) int64",
      tuple(xb.shape) == (64, 3, 64, 32) and tuple(yb.shape) == (64,) and yb.dtype == torch.int64
      and tuple(ab.shape) == (64,) and tuple(gb.shape) == (64,))

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
