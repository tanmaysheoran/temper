"""Deterministic hierarchical seed utilities for Temper v4."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

import numpy as np

SplitName = Literal["dev", "train", "val", "locked", "twin", "birth", "preflight", "dtg"]


def seed_for(*parts: object) -> int:
    """Return a deterministic unsigned 64-bit integer seed from arbitrary JSON-serializable parts."""
    payload = json.dumps(parts, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def split_seed(root_seed: int, split: SplitName, *extra: object) -> int:
    """Derive a split-isolated seed namespace so dev/train/val/locked streams never collide."""
    return seed_for("temper_v4", int(root_seed), split, *extra)


def make_rng(*parts: object) -> np.random.Generator:
    """Return an isolated NumPy PCG64 Generator seeded deterministically from parts."""
    return np.random.default_rng(seed_for(*parts))
