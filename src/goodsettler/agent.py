"""The ``Agent``: Good Settler's policy as a game-playing object.

One ``Agent`` can play any number of seats; it keeps one GRU state per seat, reset at the start of each game.
It plays the raw policy: argmax of the logits over the legal actions (or a sample, if asked). The optional
rules layer (``rules="online"``) removes some legal actions before the argmax; see ``goodsettler.rules``.

    from goodsettler import Agent, Game
    agent = Agent.create()                # downloads the weights from Hugging Face on first use
    game = Game(seed=1)
    agent.reset()
    while not game.done:
        game.step(agent.act(game))
"""
from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import torch

from .engine import NUM_ACTIONS, Game
from .model import GoodSettlerNet, load_model
from .rules import RuleSet, make_rules


class Agent:
    def __init__(self, model: GoodSettlerNet, rules: Union[None, str, RuleSet] = None, sample: bool = False,
                 temperature: float = 1.0, seed: Optional[int] = None):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.rules = make_rules(rules)
        self.sample = bool(sample)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self.hidden: Dict[int, torch.Tensor] = {}
        self.last_value: Dict[int, float] = {}
        self.stats = {"decisions": 0, "rules_removed": 0, "rules_refused": 0}

    @classmethod
    def create(cls, model: Union[None, str, GoodSettlerNet] = None, rules: Union[None, str, RuleSet] = None,
               device: str = "cpu", **kwargs) -> "Agent":
        """Build an agent from a loaded net, a local weights directory, a Hugging Face repo id, or the default."""
        net = model if isinstance(model, GoodSettlerNet) else load_model(model, device=device)
        return cls(net, rules=rules, **kwargs)

    def reset(self, seat: Optional[int] = None) -> None:
        """Forget the GRU state (all seats, or one). Call at the start of every game."""
        if seat is None:
            self.hidden.clear()
            self.last_value.clear()
            if self.rules is not None:
                self.rules.reset()
        else:
            self.hidden.pop(int(seat), None)
            self.last_value.pop(int(seat), None)

    def _hidden(self, seat: int) -> torch.Tensor:
        h = self.hidden.get(seat)
        if h is None:
            h = self.model.initial_hidden(1, device=self.device)
        return h

    @torch.inference_mode()
    def policy(self, obs: np.ndarray, seat: int, update: bool = True):
        """Run the net on one 1084-float observation for ``seat``. Returns (logits[286] numpy, value float)."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)[None]
        logits, value, h = self.model(x, self._hidden(seat))
        if update:
            self.hidden[seat] = h.detach()
            self.last_value[seat] = float(value[0])
        return logits[0].float().cpu().numpy(), float(value[0])

    def choose(self, logits: np.ndarray, legal: np.ndarray) -> int:
        """Pick an action from logits restricted to a bool[286] legal mask (argmax, or a sample)."""
        idx = np.flatnonzero(legal)
        if idx.size == 0:
            raise ValueError("no legal action")
        v = logits[idx].astype(np.float64)
        v = np.where(np.isfinite(v), v, -np.inf)
        if not np.isfinite(v).any():
            return int(idx[0])
        if not self.sample:
            return int(idx[int(np.argmax(v))])
        z = (v - v.max()) / max(self.temperature, 1e-6)
        p = np.exp(z)
        p /= p.sum()
        return int(idx[int(self.rng.choice(len(idx), p=p))])

    def act(self, game: Game, seat: Optional[int] = None) -> int:
        """Choose the action for the seat to act in ``game`` (updates that seat's GRU state)."""
        seat = game.actor if seat is None else int(seat)
        legal = game.legal_mask()
        logits, _ = self.policy(game.observation(seat), seat)
        self.stats["decisions"] += 1
        if self.rules is None:
            return self.choose(logits, legal)
        allowed = self.rules.filter(game, seat, legal)
        if allowed.any():
            self.stats["rules_removed"] += int(legal.sum() - allowed.sum())
            legal = allowed
        while True:
            a = self.choose(logits, legal)
            ok, reason = self.rules.admit(game, seat, a)
            if ok:
                break
            self.stats["rules_refused"] += 1
            key = f"refused_{reason}"
            self.stats[key] = self.stats.get(key, 0) + 1
            legal = legal.copy()
            legal[a] = False
        self.rules.observe(game, seat, a)
        return a

    def act_from_observation(self, obs: np.ndarray, legal: np.ndarray, seat: int) -> int:
        """Engine-agnostic entry point: a 1084-float observation and a bool[286] mask (no rules layer)."""
        legal = np.asarray(legal, dtype=bool)
        if legal.shape != (NUM_ACTIONS,):
            raise ValueError(f"legal mask must be bool[{NUM_ACTIONS}]")
        logits, _ = self.policy(obs, int(seat))
        self.stats["decisions"] += 1
        return self.choose(logits, legal)
