#!/usr/bin/env python3
"""Distill pairwise starter quarterstaff preferences. See RIVERBANK.md for data and limitations.

The simulator compares the same generated encounters for both weapons. Only
the fit uses NumPy. Inference reads six nonnegative coefficients from the
build profile, independent of the live encounter controller.
"""

from __future__ import annotations

import json

import numpy as np

# Required character level, physical min/max, attacks per second, crit chance.
# Wrapped and Long are used for training. Gothic is reserved for validation.
BASES = np.array([[1, 7, 12, 1.4, 10], [4, 8, 17, 1.35, 10], [11, 16, 26, 1.3, 13]])
FEATURES = ("physical", "elemental", "chaos", "crit", "speed", "melee")


def pairs(seed: int, count: int, validation: bool):
    """Sample two offers around the same plain staff, with independent rolls."""
    rng = np.random.default_rng(seed)
    indices = np.full(count, 2) if validation else rng.integers(0, 2, count)
    _, lo, hi, base_speed, base_crit = BASES[indices].T[:, :, None]
    size = count, 2

    # Original, synthetic modifier distributions. These are not game drop rates.
    def roll(chance, top):
        return (rng.random(size) < chance) * rng.uniform(0, top, size)

    base_hit = (lo + hi) * 0.5
    phys = base_hit * (rng.uniform(0.68, 1.2, size) + roll(0.48, 0.65))
    ele = base_hit * roll(0.45, 0.75)
    chaos = base_hit * roll(0.1, 0.45)
    aps = base_speed * (rng.uniform(0.9, 1.08, size) + roll(0.32, 0.18))
    crit = base_crit + roll(0.24, 6)
    melee = (rng.random(size) < 0.10).astype(float)
    scale = aps / (base_speed * base_hit)
    features = np.stack([phys * scale, ele * scale, chaos * scale, crit / 100, aps / base_speed, melee], axis=2)

    # Score in shared packs and single-target windows. Vary mitigation, usable
    # combat time, attack passives and hit points. Model an uncharged, level-1
    # slam at 140% damage, 60% attack speed and 60% conversion to lightning.
    # Keep the teaching distribution separate from any private recordings.
    value = np.zeros(size)
    for _ in range(48):

        def env(low, high):
            return rng.uniform(low, high, (count, 1))

        pack = rng.random((count, 1)) < 0.46
        armor = env(0.78, 1.0)
        resist = env(0.65, 1.0)
        attack = env(1.0, 1.25)
        speed = aps * env(1.0, 1.12)
        multiplier = attack * (1.0 + crit / 100.0) * (1.0 + 0.04 * melee)
        strike = (phys * armor + ele * resist + chaos * 0.92) * multiplier
        slam = (phys * (0.40 * armor + 0.60 * resist) + ele * resist + chaos * 0.92) * multiplier * 1.40
        # A pack starts with a slam. A single target gets only basic strikes.
        # Charge a recovery cost if time to clear exceeds a short opening.
        hp = np.where(pack, env(1.3, 3.7), env(3.0, 14.0)) * base_hit
        remaining = np.maximum(0.0, hp - pack * slam)
        duration = (np.ceil(remaining / strike) + pack / 0.60) / speed
        window = env(1.2, 2.8)
        duration += np.floor(duration / window) * 0.32
        value -= np.log(duration) / 48
    return features[:, 0] - features[:, 1], value[:, 0] - value[:, 1]


def fit():
    """Fit soft pair preferences with projected gradient descent and a fixed seed."""
    x, gain = pairs(371, 6144, False)
    y = 1 / (1 + np.exp(-gain * 9.0))
    w = np.zeros(x.shape[1])
    scale = x.std(axis=0)
    x /= scale
    for _ in range(240):
        errors = 1 / (1 + np.exp(-(x @ w))) - y
        w = np.maximum(0.0, w - 1.5 * (x.T @ errors) / len(y))
    w = np.round(w / scale, 6)
    v, target = pairs(1801, 1536, True)
    strong = np.abs(target) >= 0.08

    def hits(scores, mask=slice(None)):
        return int(((scores > 0) == (target > 0))[mask].sum())

    return {
        "weights": dict(zip(FEATURES, w.tolist())),
        "pairs": len(x),
        "held_out": len(v),
        "clear_preferences": int(strong.sum()),
        "clear_correct": hits(v @ w, strong),
        "correct": hits(v @ w),
        "plain_dps_correct": hits(v[:, :3].sum(axis=1)),
    }


if __name__ == "__main__":
    print(json.dumps(fit(), indent=2))
