"""Keep training Good Settler with self-play PPO on the CPU.

A small, generic actor-critic loop: play games with the current policy (sampling over legal actions), score each
seat +1 for a win and -1 otherwise, compute GAE advantages from the value head, and take clipped PPO steps.
The GRU state is stored with every step and treated as an input during the update (no backpropagation through
time). The result is saved in the release format (model.safetensors + config.json), so it loads with
``goodsettler.load_model(out_dir)`` and plays through the same ``Agent`` API.

    python train/finetune.py --init GoodStartLabs/good-settler --out runs/ft1 --minutes 10
    python train/finetune.py --init ./weights --out runs/ft2 --opponents frozen --lr 5e-6

Options worth knowing:
    --opponents self     all four seats are the learner (default)
    --opponents frozen   one seat per game is the learner, the other three are a frozen copy of the start weights
    --resume             continue from the optimizer state and weights in --out
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from goodsettler import Game, GoodSettlerNet, load_model

NEG = -1e9


@dataclass
class Trajectory:
    obs: List[np.ndarray] = field(default_factory=list)
    legal: List[np.ndarray] = field(default_factory=list)
    hidden: List[torch.Tensor] = field(default_factory=list)
    action: List[int] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    value: List[float] = field(default_factory=list)


def masked_logits(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~legal, NEG)


@torch.no_grad()
def rollout(learner: GoodSettlerNet, frozen: Optional[GoodSettlerNet], seeds: List[int], temperature: float,
            gen: torch.Generator, max_steps: int = 20000) -> Tuple[List[Tuple[Trajectory, float]], Dict]:
    """Play len(seeds) games side by side; return learner trajectories with their final reward."""
    games = [Game(seed=s) for s in seeds]
    learner_seat = {gi: (None if frozen is None else s % 4) for gi, s in enumerate(seeds)}
    hidden: Dict[Tuple[int, int], torch.Tensor] = {}
    trajs: Dict[Tuple[int, int], Trajectory] = {}
    steps = [0] * len(games)
    stats = {"games": len(games), "learner_wins": 0, "learner_games": 0, "steps": 0}

    def is_learner(gi: int, seat: int) -> bool:
        return learner_seat[gi] is None or learner_seat[gi] == seat

    while True:
        live = [gi for gi, g in enumerate(games) if not g.done and steps[gi] < max_steps]
        if not live:
            break
        for net, group in ((learner, [gi for gi in live if is_learner(gi, games[gi].actor)]),
                           (frozen, [gi for gi in live if not is_learner(gi, games[gi].actor)])):
            if not group:
                continue
            seats = [games[gi].actor for gi in group]
            obs = np.stack([games[gi].observation(s) for gi, s in zip(group, seats)])
            legal = np.stack([games[gi].legal_mask() for gi in group])
            h_in = torch.cat([hidden.get((gi, s), net.initial_hidden(1)) for gi, s in zip(group, seats)])
            logits, value, h_out = net(torch.from_numpy(obs), h_in)
            lg = masked_logits(logits / temperature, torch.from_numpy(legal))
            dist = torch.distributions.Categorical(logits=lg)
            act = torch.multinomial(dist.probs, 1, generator=gen)[:, 0]
            logp = dist.log_prob(act)
            for j, (gi, s) in enumerate(zip(group, seats)):
                hidden[(gi, s)] = h_out[j:j + 1]
                if net is learner:
                    t = trajs.setdefault((gi, s), Trajectory())
                    t.obs.append(obs[j])
                    t.legal.append(legal[j])
                    t.hidden.append(h_in[j])
                    t.action.append(int(act[j]))
                    t.logp.append(float(logp[j]))
                    t.value.append(float(value[j]))
                games[gi].step(int(act[j]))
                steps[gi] += 1

    out = []
    for (gi, s), t in trajs.items():
        w = games[gi].winner
        reward = 0.0 if w is None else (1.0 if w == s else -1.0)
        out.append((t, reward))
    for gi, g in enumerate(games):
        if learner_seat[gi] is not None:
            stats["learner_games"] += 1
            stats["learner_wins"] += int(g.winner == learner_seat[gi])
    stats["steps"] = int(sum(steps))
    return out, stats


def build_batch(trajs: List[Tuple[Trajectory, float]], gamma: float, lam: float) -> Dict[str, torch.Tensor]:
    obs, legal, hid, act, logp, adv, ret = [], [], [], [], [], [], []
    for t, reward in trajs:
        v = np.array(t.value + [0.0], dtype=np.float64)
        r = np.zeros(len(t.value), dtype=np.float64)
        r[-1] = reward
        a = np.zeros(len(t.value), dtype=np.float64)
        last = 0.0
        for i in reversed(range(len(t.value))):
            delta = r[i] + gamma * v[i + 1] - v[i]
            last = delta + gamma * lam * last
            a[i] = last
        obs += t.obs
        legal += t.legal
        hid += t.hidden
        act += t.action
        logp += t.logp
        adv.append(a)
        ret.append(a + v[:-1])
    return {
        "obs": torch.from_numpy(np.stack(obs)),
        "legal": torch.from_numpy(np.stack(legal)),
        "hidden": torch.stack(hid),
        "action": torch.tensor(act, dtype=torch.long),
        "logp": torch.tensor(logp, dtype=torch.float32),
        "adv": torch.from_numpy(np.concatenate(adv)).float(),
        "ret": torch.from_numpy(np.concatenate(ret)).float(),
    }


def ppo_update(net: GoodSettlerNet, opt: torch.optim.Optimizer, batch: Dict[str, torch.Tensor], args) -> Dict:
    n = batch["action"].shape[0]
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    net.train()
    logs = {"loss": [], "policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    stop = False
    for _ in range(args.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, args.minibatch):
            idx = perm[i:i + args.minibatch]
            logits, value, _ = net(batch["obs"][idx], batch["hidden"][idx])
            lg = masked_logits(logits / args.temperature, batch["legal"][idx])
            logp_all = F.log_softmax(lg, -1)
            logp = logp_all.gather(1, batch["action"][idx, None])[:, 0]
            ratio = torch.exp(logp - batch["logp"][idx])
            a = adv[idx]
            pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            vl = 0.5 * (value - batch["ret"][idx]).pow(2).mean()
            ent = -(logp_all.exp() * logp_all).sum(-1).mean()
            loss = pg + args.vf_coef * vl - args.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
            opt.step()
            with torch.no_grad():
                kl = (batch["logp"][idx] - logp).mean().item()
                logs["approx_kl"].append(kl)
                logs["clip_frac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
            logs["loss"].append(loss.item())
            logs["policy_loss"].append(pg.item())
            logs["value_loss"].append(vl.item())
            logs["entropy"].append(ent.item())
            if args.target_kl and kl > 1.5 * args.target_kl:
                stop = True
                break
        if stop:
            break
    net.eval()
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in logs.items()}
    out["early_stop"] = stop
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Self-play PPO fine-tuning for Good Settler (CPU)")
    ap.add_argument("--init", default=None, help="start weights: directory or Hugging Face repo id (default: release)")
    ap.add_argument("--out", required=True, help="output directory (model.safetensors, config.json, metrics.jsonl)")
    ap.add_argument("--minutes", type=float, default=10.0, help="wall-clock budget")
    ap.add_argument("--iterations", type=int, default=0, help="stop after this many iterations (0 = time only)")
    ap.add_argument("--games-per-iter", type=int, default=8)
    ap.add_argument("--opponents", choices=["self", "frozen"], default="self")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--temperature", type=float, default=1.0, help="sampling temperature for self-play")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    state_path = os.path.join(args.out, "trainer_state.pt")

    start_iter = 0
    if args.resume and os.path.exists(state_path):
        net = GoodSettlerNet.from_directory(args.out)
    else:
        net = load_model(args.init)
    frozen = None
    if args.opponents == "frozen":
        frozen = load_model(args.init).eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    if args.resume and os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        opt.load_state_dict(st["optimizer"])
        start_iter = int(st["iteration"])
    gen = torch.Generator().manual_seed(args.seed + start_iter)

    t0 = time.time()
    budget = args.minutes * 60.0
    it = start_iter
    with open(os.path.join(args.out, "metrics.jsonl"), "a") as log:
        while True:
            if args.iterations and it - start_iter >= args.iterations:
                break
            elapsed = time.time() - t0
            if it > start_iter and elapsed + (elapsed / (it - start_iter)) > budget:
                break
            seeds = [args.seed * 1_000_003 + it * args.games_per_iter + k for k in range(args.games_per_iter)]
            t_roll = time.time()
            trajs, stats = rollout(net, frozen, seeds, args.temperature, gen)
            t_upd = time.time()
            batch = build_batch(trajs, args.gamma, args.lam)
            upd = ppo_update(net, opt, batch, args)
            it += 1
            net.save_pretrained(args.out)
            torch.save({"optimizer": opt.state_dict(), "iteration": it, "args": vars(args)}, state_path)
            row = {"iteration": it, "samples": int(batch["action"].shape[0]), **stats, **upd,
                   "rollout_s": round(t_upd - t_roll, 1), "update_s": round(time.time() - t_upd, 1),
                   "elapsed_s": round(time.time() - t0, 1)}
            if stats["learner_games"]:
                row["learner_win_rate"] = stats["learner_wins"] / stats["learner_games"]
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            if not np.isfinite(upd["loss"]):
                print("non-finite loss; stopping")
                return 1
    print(f"saved {args.out} after {it - start_iter} iterations in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
