"""Checks the source-image ids added to dominoes.py.

    python src/check_ids.py [--ref <path to an older dominoes.py>]

Three properties:
  1. Asking for ids changes nothing: x, y, a are byte-identical with and
     without return_ids, and (with --ref) identical to an older dominoes.py
     that had no ids at all. This is what guarantees new runs train on exactly
     the same data as the existing ones.
  2. Each id points at the right image: the bottom half of example i equals
     CIFAR-10 image vehicle_id[i], the top half equals MNIST image digit_id[i]
     (padded and copied to 3 channels the same way dominoes.py does), and the
     source image's class matches y (vehicle) or a (digit).
  3. Within a split no source image is used twice (ids are unique).
Exit code 0 means every check passed.
"""
import argparse
import importlib.util
import sys

import numpy as np
from torchvision import datasets

import dominoes as D
from common import resolve

ROOT = str(resolve("data"))
fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


parser = argparse.ArgumentParser()
parser.add_argument("--ref", help="an older dominoes.py to compare x, y, a against")
args = parser.parse_args()

ref = None
if args.ref:
    spec = importlib.util.spec_from_file_location("dominoes_ref", args.ref)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

raw = {}
for train in (True, False):
    c = datasets.CIFAR10(ROOT, train=train, download=False)
    m = datasets.MNIST(ROOT, train=train, download=False)
    raw[train] = (c.data, np.array(c.targets), m.data.numpy(), m.targets.numpy())

CASES = [("train", 0.95, 0), ("train", 0.99, 2), ("train", 0.8, 1), ("val", None, 0), ("test", None, 0)]
for split, p, seed in CASES:
    tag = f"{split} p={p} seed={seed}"
    x0, y0, a0 = D.make_dominoes(ROOT, split, p, "cifar", seed)
    x, y, a, vid, did = D.make_dominoes(ROOT, split, p, "cifar", seed, return_ids=True)
    check(f"{tag}: x, y, a unchanged by return_ids",
          np.array_equal(x0, x) and np.array_equal(y0, y) and np.array_equal(a0, a))
    if ref is not None:
        xr, yr, ar = ref.make_dominoes(ROOT, split, p, "cifar", seed)
        check(f"{tag}: x, y, a identical to the reference dominoes.py",
              np.array_equal(xr, x) and np.array_equal(yr, y) and np.array_equal(ar, a))

    cx, ct, mx, mt = raw[split != "test"]
    mnist_img = np.repeat(np.pad(mx[did], ((0, 0), (2, 2), (2, 2)))[..., None], 3, axis=-1)
    check(f"{tag}: bottom half == CIFAR image vehicle_id", np.array_equal(x[:, 32:], cx[vid]))
    check(f"{tag}: top half == MNIST image digit_id", np.array_equal(x[:, :32], mnist_img))
    check(f"{tag}: vehicle class matches y, digit matches a",
          np.array_equal(np.array(D.CIFAR_CLASSES)[y], ct[vid])
          and np.array_equal(np.array(D.MNIST_DIGITS)[a], mt[did]))
    check(f"{tag}: ids unique within the split",
          len(np.unique(vid)) == len(vid) and len(np.unique(did)) == len(did))

ds = D.Dominoes(ROOT, split="val")
check("Dominoes dataset exposes vehicle_id / digit_id",
      ds.vehicle_id.shape == ds.y.shape and ds.digit_id.shape == ds.y.shape)

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
