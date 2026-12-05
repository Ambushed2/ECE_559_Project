"""Dominoes: an MNIST digit stacked on top of a CIFAR-10 image (64 x 32, RGB).

One half (the "core") determines the label y. The other half (the "spurious"
half) shows a class a that agrees with y in a fraction p of examples.

    group g = 2*y + a
        g=0: y=0, a=0  (majority)      g=1: y=0, a=1  (minority)
        g=2: y=1, a=0  (minority)      g=3: y=1, a=1  (majority)

Classes and layout follow Kirichenko et al. (2022), MNIST-CIFAR Dominoes:
MNIST {0, 1} on top, CIFAR-10 {car, truck} on the bottom, label from the bottom.

Three splits, with no source image shared between them:
    train  80% of the CIFAR-10 / MNIST training images
    val    the other 20% (use this to choose thresholds)
    test   the CIFAR-10 / MNIST test images

Within a split, every source image is used at most once, and every split has
the same number of examples per class whichever half is the core.

Run `python dominoes.py` to print group counts and save a sample grid.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets

CIFAR_CLASSES = (1, 9)  # automobile, truck  -> binary class 0, 1
MNIST_DIGITS = (0, 1)   # digit 0, digit 1   -> binary class 0, 1

VAL_FRAC = 0.2          # share of the training images held out for validation
SPLIT_SEED = 0          # fixes which images land in train vs. val; do not vary per run


def _load_cifar(root, train):
    """Returns ([images of class 0, images of class 1], [their ids]).

    Images are (n, 32, 32, 3) uint8. An image's id is its index in the
    torchvision CIFAR-10 training set (train=True) or test set (train=False),
    so any Dominoes example can be traced back to the exact source image.
    """
    ds = datasets.CIFAR10(root, train=train, download=True)
    x = ds.data                    # (N, 32, 32, 3) uint8
    t = np.array(ds.targets)       # targets is a Python list
    return [x[t == c] for c in CIFAR_CLASSES], [np.flatnonzero(t == c) for c in CIFAR_CLASSES]


def _load_mnist(root, train):
    """Same format as _load_cifar: MNIST padded to 32x32 and copied to 3 channels.
    Ids are indices into the torchvision MNIST training or test set."""
    ds = datasets.MNIST(root, train=train, download=True)
    x = ds.data.numpy()            # (N, 28, 28) uint8
    t = ds.targets.numpy()
    out, ids = [], []
    for d in MNIST_DIGITS:
        xd = x[t == d]
        xd = np.pad(xd, ((0, 0), (2, 2), (2, 2)))   # 28x28 -> 32x32, black border
        xd = np.repeat(xd[..., None], 3, axis=-1)   # grayscale -> 3 identical channels
        out.append(xd)
        ids.append(np.flatnonzero(t == d))
    return out, ids


def _pools(root, split):
    """The source images available to one split: (cifar, mnist), each a list of
    two arrays (binary class 0, binary class 1).

    Each class is put in a fixed random order (SPLIT_SEED). For the training
    images, the first 80% go to "train" and the rest to "val". The order and the
    cut do not depend on p, core, or seed, so the three splits never overlap.

    Returns (pools, id_pools): id_pools has the same nesting, holding each
    image's source id (see _load_cifar), reordered and cut identically.
    """
    from_train = split in ("train", "val")
    sources = (_load_cifar(root, from_train), _load_mnist(root, from_train))
    pools, id_pools = [], []
    for s, (source, source_ids) in enumerate(sources):
        per_class, per_class_ids = [], []
        for c, imgs in enumerate(source):
            order = np.random.default_rng([SPLIT_SEED, s, c, int(from_train)]).permutation(len(imgs))
            if from_train:
                cut = int(round((1 - VAL_FRAC) * len(imgs)))
                order = order[:cut] if split == "train" else order[cut:]
            per_class.append(imgs[order])
            per_class_ids.append(source_ids[c][order])
        pools.append(per_class)
        id_pools.append(per_class_ids)
    return pools, id_pools


def make_dominoes(root="data", split="train", p=None, core="cifar", seed=0, n_per_class=None,
                  return_ids=False):
    """Builds the arrays for one split.

    split: "train", "val", or "test".
    p:     fraction of examples where the spurious class agrees with the label.
           Required for "train". Defaults to 0.5 for "val" and "test", which
           makes all four groups the same size.
    core:  "cifar" or "mnist" -- which half determines the label.
    seed:  controls which examples are the minority ones and which spurious
           image each core image is paired with. It does not change which
           source images are in the split.
    n_per_class: examples per class. Default: the largest number that both
           core settings can supply (4000 train, 1000 val, 980 test), so that
           swapping `core` changes nothing but which half carries the label.

    return_ids: also return vehicle_id and digit_id (N,), the index of each
           example's CIFAR-10 and MNIST source image in the torchvision
           train set (train/val splits) or test set (test split). Asking for
           ids draws no extra random numbers, so x, y and a are identical
           with or without them (checked in check_ids.py).

    Returns x (N, 64, 32, 3) uint8, y (N,), a (N,)[, vehicle_id, digit_id].
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")
    if core not in ("cifar", "mnist"):
        raise ValueError(f"core must be 'cifar' or 'mnist', got {core!r}")
    if p is None:
        if split == "train":
            raise ValueError("pass p (the spurious correlation strength) for the train split")
        p = 0.5
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be between 0 and 1, got {p}")

    (cifar, mnist), (cifar_ids, mnist_ids) = _pools(root, split)
    largest = min(len(pool) for pool in cifar + mnist)
    n = largest if n_per_class is None else n_per_class
    if not 0 < n <= largest:
        raise ValueError(f"n_per_class must be between 1 and {largest} for split={split!r}, got {n}")
    core_src, spur_src = (cifar, mnist) if core == "cifar" else (mnist, cifar)
    core_ids, spur_ids = (cifar_ids, mnist_ids) if core == "cifar" else (mnist_ids, cifar_ids)

    rng = np.random.default_rng(seed)

    # Labels, and the spurious class of each example.
    # In each class exactly round(p*n) examples agree (a == y); the rest disagree.
    y = np.repeat([0, 1], n)
    a = np.empty(2 * n, dtype=np.int64)
    for cls in (0, 1):
        a_cls = np.full(n, 1 - cls)
        a_cls[: int(round(p * n))] = cls
        rng.shuffle(a_cls)
        a[cls * n:(cls + 1) * n] = a_cls

    # Core half: the first n images of each class, each used once.
    x_core = np.concatenate([core_src[0][:n], core_src[1][:n]])
    id_core = np.concatenate([core_ids[0][:n], core_ids[1][:n]])

    # Spurious half: each example gets a different image of class a.
    # Exactly n examples have a == 0 and n have a == 1, and every pool holds at
    # least n images, so no spurious image is ever used twice.
    # The pick depends only on the rng and on how many examples have a == val,
    # never on which core image an example holds: given y, the spurious image
    # is drawn independently of the core image.
    x_spur = np.empty_like(x_core)
    id_spur = np.empty_like(id_core)
    for val in (0, 1):
        where = np.flatnonzero(a == val)
        pick = rng.permutation(len(spur_src[val]))[: len(where)]
        x_spur[where] = spur_src[val][pick]
        id_spur[where] = spur_ids[val][pick]

    # MNIST half always on top, CIFAR half always on the bottom.
    top, bottom = (x_spur, x_core) if core == "cifar" else (x_core, x_spur)
    x = np.concatenate([top, bottom], axis=1)       # stack along height -> (N, 64, 32, 3)

    perm = rng.permutation(2 * n)
    if not return_ids:
        return x[perm], y[perm], a[perm]
    vehicle_id, digit_id = (id_core, id_spur) if core == "cifar" else (id_spur, id_core)
    return x[perm], y[perm], a[perm], vehicle_id[perm], digit_id[perm]


class Dominoes(Dataset):
    """Returns (image, y, a, g). Image is float32 in [0, 1], shape (3, 64, 32)."""

    def __init__(self, root="data", split="train", p=None, core="cifar", seed=0, n_per_class=None):
        x, y, a, vid, did = make_dominoes(root, split, p, core, seed, n_per_class, return_ids=True)
        # Source-image ids (see make_dominoes); saved with the logits so an
        # analysis can tell which vehicle and which digit each row shows.
        self.vehicle_id = torch.from_numpy(vid).long()
        self.digit_id = torch.from_numpy(did).long()
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW, uint8
        self.y = torch.from_numpy(y).long()
        self.a = torch.from_numpy(a).long()
        self.g = 2 * self.y + self.a

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i].float() / 255.0, self.y[i], self.a[i], self.g[i]

    def group_counts(self):
        return torch.bincount(self.g, minlength=4).tolist()


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    for name, kwargs in [
        ("train p=0.95", dict(split="train", p=0.95)),
        ("train p=0.99", dict(split="train", p=0.99)),
        ("val   p=0.50", dict(split="val")),
        ("test  p=0.50", dict(split="test")),
    ]:
        ds = Dominoes(**kwargs)
        print(f"{name}: N={len(ds)}  groups [g0, g1, g2, g3] = {ds.group_counts()}")

    # One row per group, 6 examples each. Look at this before training anything.
    ds = Dominoes(split="train", p=0.95)
    fig, axes = plt.subplots(4, 6, figsize=(6, 8))
    for g in range(4):
        idx = (ds.g == g).nonzero().squeeze(1)[:6]
        for j, i in enumerate(idx):
            axes[g, j].imshow(ds.x[i].permute(1, 2, 0).numpy())
            axes[g, j].axis("off")
        axes[g, 0].set_title(f"g={g}", fontsize=8, loc="left")
    fig.savefig("dominoes_sample.png", dpi=150, bbox_inches="tight")
    print("saved dominoes_sample.png")
