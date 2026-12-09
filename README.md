# Good Settler

Good Settler is a 4-player Catan AI. It plays the full base game, including player-to-player trading, and reached
a peak rating of **1670 (Platinum I)** in ranked 4-player games on Colonist.io, **#53 in New York**, #604 in the
US and #1,559 globally. To our knowledge it is the strongest 4-player Catan AI that plays the full game, including
player-to-player trading.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rating-dark.svg">
  <img src="docs/rating.svg" alt="Line chart of Good Settler's rating in ranked 4-player games on Colonist.io, rising from 1300 on 11 September 2026 to a peak of 1670 on 20 September 2026 (#53 in New York), with five circles marking model updates.">
</picture>

*Rated 4-player play on Colonist.io as our pipeline iterated; each mark is a model update.*

Over 62 rated games the released weights won 17 (27%; an even share at a 4-player table is 25%), with an average finishing position of 2.39.

This repository has everything needed to run it and to keep training it:

- a fast C++ game engine (base game, 4 players, 10 victory points), built as a small native library;
- the observation and feature encoders;
- the model (a 4.6M-parameter board transformer with a recurrent memory) and its loader;
- an `Agent` API, with an optional rules layer that reproduces part of the trade limits used in rated play;
- a self-play script and a fine-tuning script.

The weights are on Hugging Face: [`GoodStartLabs/good-settler`](https://huggingface.co/GoodStartLabs/good-settler).

## Install

Python 3.10 or newer, and a C++20 compiler (Xcode command line tools on macOS, g++ 10+ or clang on Linux).

```bash
pip install "git+https://github.com/GoodStartLabs/good-settler.git"
```

or from a clone:

```bash
git clone https://github.com/GoodStartLabs/good-settler.git
cd good-settler
pip install -e ".[test]"
pytest
```

The repositories are private for now. For the weights, log in once with `huggingface-cli login` (or set
`HF_TOKEN`), or download them to a folder and point `GOODSETTLER_MODEL` at it.

## Quickstart

```python
from goodsettler import Agent, Game

agent = Agent.create()                 # downloads GoodStartLabs/good-settler on first use
game = Game(seed=7)
agent.reset()                          # one GRU state per seat; reset at the start of every game
while not game.done:
    game.step(agent.act(game))         # the agent plays whichever seat is to act
print("winner:", game.winner, "VP:", game.vp.tolist(), "turns:", game.turn_count)
```

The same `Agent` can fill any number of seats. To mix players, give each seat its own object:

```python
from goodsettler import Agent, RandomPlayer, play_game

gs = Agent.create(rules="online")      # closest to the rated setup (see docs/rules.md)
record = play_game([gs, RandomPlayer(1), RandomPlayer(2), RandomPlayer(3)], seed=0)
print(record.winner, record.vp)
```

If you have your own engine, `agent.act_from_observation(obs, legal_mask, seat)` takes a 1084-float observation
and a boolean mask over the 286 actions (see [docs/observation.md](docs/observation.md) and
[docs/actions.md](docs/actions.md)).

From the command line:

```bash
good-settler-selfplay --games 10                         # four Good Settlers
good-settler-selfplay --games 20 --opponents random      # one Good Settler, three random players
python examples/selfplay_demo.py --seed 3 --rules online  # one game, with a summary of what each seat did
```

## How it plays

`Agent.act` runs the network on the observation of the seat to act and takes the highest-scoring legal action
(argmax; ties go to the lowest action id). There is no search. Each seat has its own recurrent state, carried for
the whole game.

`rules=None` (the default) plays the raw policy. `rules="online"` adds a thin layer that removes some legal
actions: at most two trade offers per turn, no repeated offers, no offers while an opponent is close to winning,
only knights before the roll, and a fixed choice of trade partner. The peak rating above was reached under trade limits that this layer reproduces in part.
See [docs/rules.md](docs/rules.md).

## Keep training

`train/finetune.py` continues training from the released weights with self-play PPO on the CPU:

```bash
python train/finetune.py --init GoodStartLabs/good-settler --out runs/ft1 --minutes 30
python train/finetune.py --init runs/ft1 --out runs/ft2 --opponents frozen --lr 5e-6 --minutes 60
```

It plays batches of games with the current policy, scores each seat +1 for a win and -1 for a loss, computes
advantages from the value head, and takes clipped policy-gradient steps. It saves in the release format, so the
result loads the same way:

```python
agent = Agent.create("runs/ft1")
```

`--opponents frozen` trains one seat per game against three copies of the starting weights. `--resume` continues
a run. Run `python train/finetune.py --help` for every option. The script is a plain starting point: reward
shaping, larger batches, opponent pools or search-based targets are all up to you.

## Documentation

- [docs/observation.md](docs/observation.md): the 1084-float observation and the 63 extra features (1147 inputs).
- [docs/actions.md](docs/actions.md): the 286 actions and the trading protocol.
- [docs/checkpoint.md](docs/checkpoint.md): `config.json`, `model.safetensors` and the architecture.
- [docs/rules.md](docs/rules.md): the engine's rules and the online rules layer.

## Limits

- Base game only, 4 players, 10 victory points.
- Trades follow the engine's structured protocol (one open offer at a time, accept or decline, no counter-offers).
  Good Settler trades well against bots, but this is not human-level negotiation, and it does not chat.
- Raw argmax policy: deterministic given the game, and it can repeat itself in ways a person would notice.

## Training

Good Settler was trained with Good Start Labs' proprietary auto-research pipeline.

## License

Apache-2.0 for the code and the weights; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The engine in `csrc/core/`
and the board tables in `src/goodsettler/topology.py` are derived from fastCatan (MIT, Copyright (c) 2026 s1nbo)
and keep that notice ([csrc/core/LICENSE](csrc/core/LICENSE)).
