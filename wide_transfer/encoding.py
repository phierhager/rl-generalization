"""Fixed observation tokens and an action mesh for numerical interfaces."""

import hashlib
import json

import numpy as np


BINS = 7
LEVELS = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)


def category(value) -> int:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8, person=b"wide-category").digest(), "big")


def numeric(value, low, high) -> int:
    vector = np.asarray(value, dtype=float).ravel()
    lows = np.broadcast_to(np.asarray(low, dtype=float), np.shape(value)).ravel()
    highs = np.broadcast_to(np.asarray(high, dtype=float), np.shape(value)).ravel()
    bounded = np.isfinite(lows) & np.isfinite(highs) & (highs > lows)
    scale = np.arctan(vector) / np.pi + 0.5
    scale[bounded] = (vector[bounded] - lows[bounded]) / (highs[bounded] - lows[bounded])
    if not np.all(np.isfinite(scale)):
        raise ValueError("numeric observations must be finite")
    bins = np.clip(np.floor(BINS * scale), 0, BINS - 1).astype(int)
    return category(bins)


def mesh(low, high):
    low, high = map(np.asarray, (low, high))
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(low >= high):
        raise ValueError("numerical actions require finite actuator bounds")
    center = (low + high) / 2
    half = (high - low) / 2
    catalogue = [center.copy()]
    for i in range(low.size):
        for level in LEVELS:
            if level != 0:
                action = center.copy()
                action.flat[i] += level * half.flat[i]
                catalogue.append(action)
    return tuple(catalogue)
