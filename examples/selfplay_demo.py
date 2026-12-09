"""Four Good Settlers play one game; print what happened.

    python examples/selfplay_demo.py                  # weights from Hugging Face (needs access to the repo)
    python examples/selfplay_demo.py --model ./weights --seed 3 --rules online
"""
import argparse
from collections import Counter

import torch

from goodsettler import Agent, Game

RESOURCES = ("brick", "lumber", "wool", "grain", "ore")


def family(a: int) -> str:
    if a < 54:
        return "settlement"
    if a < 108:
        return "city"
    if a < 180:
        return "road"
    if a == 180:
        return "roll"
    if a == 181:
        return "end turn"
    if a < 187:
        return "discard"
    if a < 206:
        return "move robber"
    if a < 210:
        return "steal"
    if a < 235:
        return "bank/port trade"
    if a == 235:
        return "buy dev card"
    if a < 268:
        return "play dev card"
    if a < 278:
        return "compose offer"
    if a == 278:
        return "open offer"
    if a == 279:
        return "accept offer"
    if a == 280:
        return "decline offer"
    if a < 285:
        return "confirm trade"
    return "cancel offer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="weights directory or Hugging Face repo id")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rules", default=None, choices=[None, "online"])
    args = ap.parse_args()
    torch.set_num_threads(4)

    agent = Agent.create(args.model, rules=args.rules)
    agent.reset()
    game = Game(seed=args.seed)
    per_seat = [Counter() for _ in range(4)]
    while not game.done:
        seat = game.actor
        action = agent.act(game, seat)
        per_seat[seat][family(action)] += 1
        game.step(action)

    print(f"seed {args.seed}: seat {game.winner} wins after {game.turn_count} turns")
    print(f"victory points: {game.vp.tolist()}")
    for s in range(4):
        c = per_seat[s]
        print(f"  seat {s}: {c['settlement']} settlements, {c['city']} cities, {c['road']} roads, "
              f"{c['buy dev card']} dev cards bought, {c['play dev card']} played, "
              f"{c['bank/port trade']} bank trades, {c['open offer']} offers, {c['confirm trade']} trades made, "
              f"{c['accept offer']} offers accepted, value {agent.last_value.get(s, 0.0):+.2f}")


if __name__ == "__main__":
    main()
