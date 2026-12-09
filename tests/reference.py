"""Reference decisions of the released weights (used by test_model.test_released_weights_reference).

Regenerate:  GOODSETTLER_MODEL=<weights dir> python tests/reference.py > tests/data/reference_trace.json
"""
from __future__ import annotations

import json

import numpy as np


def trace(net, seed: int = 77, decisions: int = 400, every: int = 40) -> dict:
    from goodsettler import Agent, Game
    agent = Agent(net)
    agent.reset()
    g = Game(seed=seed)
    actions, logits, values = [], [], []
    while not g.done and len(actions) < decisions:
        seat = g.actor
        lg, v = agent.policy(g.observation(seat), seat, update=False)
        a = agent.act(g, seat)
        if len(actions) % every == 0:
            logits.append(np.round(lg.astype(np.float64), 5).tolist())
            values.append(round(float(v), 6))
        actions.append(int(a))
        g.step(a)
    return {"seed": seed, "decisions": decisions, "actions": actions, "logits": logits, "values": values}


if __name__ == "__main__":
    import torch
    from goodsettler import load_model
    torch.set_num_threads(4)
    print(json.dumps(trace(load_model())))
