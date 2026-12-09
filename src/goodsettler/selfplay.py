"""Play full games between agents and summarise them.

    python -m goodsettler.selfplay --games 4            # four Good Settlers
    python -m goodsettler.selfplay --games 4 --rules online
    python -m goodsettler.selfplay --opponents random    # one Good Settler (seat 0) vs three random players
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .engine import FLAG_TRADE_PENDING, Game

TRADE_OPEN = 278
TRADE_CONFIRM = 281
BANK_TRADE = range(210, 235)


class RandomPlayer:
    """Uniformly random legal actions. Useful as a sanity opponent."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def reset(self, seat: Optional[int] = None) -> None:
        pass

    def act(self, game: Game, seat: Optional[int] = None) -> int:
        return int(self.rng.choice(np.flatnonzero(game.legal_mask())))


@dataclass
class GameRecord:
    seed: int
    winner: Optional[int]
    vp: List[int]
    turns: int
    steps: int
    offers: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    trades: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    bank_trades: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    seconds: float = 0.0


def play_game(players: Sequence, seed: int, max_steps: int = 20000) -> GameRecord:
    """Play one game. ``players[s]`` acts for seat ``s`` (the same object may fill several seats)."""
    if len(players) != 4:
        raise ValueError("need exactly 4 players")
    t0 = time.perf_counter()
    game = Game(seed=seed)
    for p in {id(p): p for p in players}.values():
        p.reset()
    rec = GameRecord(seed=seed, winner=None, vp=[0] * 4, turns=0, steps=0)
    while not game.done and rec.steps < max_steps:
        seat = game.actor
        a = int(players[seat].act(game, seat))
        if a == TRADE_OPEN:
            rec.offers[seat] += 1
        elif TRADE_CONFIRM <= a < TRADE_CONFIRM + 4 and game.flag == FLAG_TRADE_PENDING:
            rec.trades[seat] += 1
        elif a in BANK_TRADE:
            rec.bank_trades[seat] += 1
        game.step(a)
        rec.steps += 1
    rec.winner = game.winner
    rec.vp = [int(v) for v in game.vp]
    rec.turns = game.turn_count
    rec.seconds = time.perf_counter() - t0
    return rec


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(records: Sequence[GameRecord], seats: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    n = len(records)
    wins = [sum(1 for r in records if r.winner == s) for s in range(4)]
    return {
        "games": n,
        "wins_by_seat": wins,
        "draws_or_unfinished": sum(1 for r in records if r.winner is None),
        "win_rate_by_seat": [w / n if n else 0.0 for w in wins],
        "wilson95_by_seat": [list(wilson(w, n)) for w in wins],
        "mean_vp_by_seat": [float(np.mean([r.vp[s] for r in records])) if n else 0.0 for s in range(4)],
        "mean_turns": float(np.mean([r.turns for r in records])) if n else 0.0,
        "offers_per_game": float(np.mean([sum(r.offers[s] for s in seats) for r in records])) if n else 0.0,
        "trades_per_game": float(np.mean([sum(r.trades[s] for s in seats) for r in records])) if n else 0.0,
        "bank_trades_per_game": float(np.mean([sum(r.bank_trades[s] for s in seats) for r in records])) if n else 0.0,
        "seconds_per_game": float(np.mean([r.seconds for r in records])) if n else 0.0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .agent import Agent

    ap = argparse.ArgumentParser(description="Good Settler self-play")
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="weights directory or Hugging Face repo id (default: the release)")
    ap.add_argument("--rules", default=None, choices=[None, "none", "online"])
    ap.add_argument("--opponents", default="self", choices=["self", "random"])
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch default)")
    ap.add_argument("--random-weights", action="store_true",
                    help="use an untrained network instead of the release (tests the pipeline without downloading)")
    args = ap.parse_args(argv)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    if args.random_weights:
        import torch
        from .model import GoodSettlerNet
        torch.manual_seed(args.seed)
        agent = Agent(GoodSettlerNet(), rules=args.rules)
    else:
        agent = Agent.create(args.model, rules=args.rules)
    if args.opponents == "self":
        players, ours = [agent] * 4, (0, 1, 2, 3)
    else:
        players, ours = [agent] + [RandomPlayer(seed=args.seed + 1000 + i) for i in range(3)], (0,)

    records = []
    for g in range(args.games):
        rec = play_game(players, seed=args.seed + g)
        records.append(rec)
        print(f"game {g + 1}/{args.games} seed {rec.seed}: winner seat {rec.winner}  VP {rec.vp}  "
              f"turns {rec.turns}  offers {sum(rec.offers)}  trades {sum(rec.trades)}  {rec.seconds:.1f}s", flush=True)
    s = summarise(records, ours)
    print(f"\n{s['games']} games  wins by seat {s['wins_by_seat']}  mean VP {[round(v, 2) for v in s['mean_vp_by_seat']]}")
    print(f"mean turns {s['mean_turns']:.1f}  offers/game {s['offers_per_game']:.1f}  "
          f"trades/game {s['trades_per_game']:.1f}  bank trades/game {s['bank_trades_per_game']:.1f}  "
          f"{s['seconds_per_game']:.1f}s/game")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
