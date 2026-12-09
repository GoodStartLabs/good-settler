"""Deterministic engine trajectories for the cross-platform golden test.

Each game is played by a seeded ``random.Random`` over the legal actions (every third game prefers trades,
development cards and builds so the rarer phases are reached). The digests cover the raw state bytes and the
observations of all four seats at every step, so any difference in engine behaviour or encoding shows up.

Regenerate (only after an intentional engine change):  python tests/golden.py > tests/data/engine_golden.json
"""
from __future__ import annotations

import hashlib
import json
import random

from goodsettler.engine import Game

SEEDS = list(range(123000, 123006))


def pick(rng: random.Random, legal, style: str) -> int:
    if style == "active":
        pref = [a for a in legal if a in (278, 279, 235) or 281 <= a <= 284 or 236 <= a <= 267 or a < 108]
        if pref and rng.random() < 0.6:
            return rng.choice(pref)
        cand = [a for a in legal if not (268 <= a <= 277)] or legal
        return rng.choice(cand)
    return rng.choice(legal)


def play(seed: int, max_steps: int = 30000) -> dict:
    style = "active" if seed % 3 == 2 else "random"
    rng = random.Random(seed)
    g = Game(seed=seed)
    state_digest, obs_digest = hashlib.sha256(), hashlib.sha256()
    steps = 0
    while True:
        state_digest.update(g.state_bytes)
        for p in range(4):
            obs_digest.update(g.observation(p).tobytes())
        if g.done or steps >= max_steps:
            break
        g.step(pick(rng, [int(a) for a in g.legal_actions()], style))
        steps += 1
    return {"seed": seed, "style": style, "steps": steps, "turns": g.turn_count, "vp": g.vp.tolist(),
            "state_sha256": state_digest.hexdigest(), "obs_sha256": obs_digest.hexdigest()}


if __name__ == "__main__":
    print(json.dumps([play(s) for s in SEEDS], indent=1))
