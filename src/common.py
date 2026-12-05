"""Small helpers shared by the scripts: paths, device choice, seeding, provenance."""

import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# The project folder (the one that contains src/, data/, runs/, config/).
# Every relative path in a config is resolved against it, so the scripts behave
# the same whichever folder they are launched from.
PROJECT = Path(__file__).resolve().parents[1]


def resolve(path):
    """Turns a path from a config into an absolute path inside the project."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT / path


def pick_device(requested=None):
    """Chooses where to compute: an NVIDIA GPU (Colab), else the Apple GPU, else the CPU."""
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Seeds every random number generator that training touches.

    Two runs with the same seed on the same machine and the same library
    versions follow the same sequence of random choices (weight initialisation
    and the order of the training batches). Results can still differ in the
    last decimal places between a Mac GPU, a Colab GPU and a CPU, because they
    do floating-point arithmetic in different orders. That is expected, and is
    one reason results are reported as a mean and spread over several seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_state():
    """The current commit and whether there are uncommitted changes.

    Saved with every run so a result can be traced to the exact code that made
    it. "dirty: true" means the code had edits that were not committed, so the
    commit hash alone does not identify it.
    """
    def run(*args):
        return subprocess.run(["git", *args], cwd=PROJECT, capture_output=True, text=True, timeout=10)

    try:
        commit = run("rev-parse", "HEAD")
        if commit.returncode != 0:
            return {"commit": None, "dirty": None}
        dirty = run("status", "--porcelain")
        return {"commit": commit.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def provenance(device):
    """Facts about the environment a run was made in."""
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        **git_state(),
    }


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())
