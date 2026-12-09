# Good Settler

**To our knowledge, it is the strongest 4-player Catan AI that plays the full game, including player-to-player trading.**

- Ranked 4-player play on Colonist.io: peak **1670 (Platinum I)** — **#53 in New York**, #604 United States, #1,559 globally (observed at the peak).
- Peak reached by these weights (the last model update on the chart), played as a raw policy (argmax, no search), under trade limits that the optional online rules layer (`rules="online"`) reproduces only in part.
- Our online client also handled things this release does not include: answering counter-offers, turn timing, and short chat messages.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rating-dark.svg">
  <img src="docs/rating.svg" alt="Line chart of Good Settler's rating in ranked 4-player games on Colonist.io, rising from 1300 on 11 September 2026 to a peak of 1670 on 20 September 2026 (#53 in New York), with five circles marking model updates.">
</picture>

*Rated 4-player play on Colonist.io as our pipeline iterated; each mark is a model update.*

In this repo:
- Fast C++ game engine (base game, 4 players, 10 victory points), built as a small native library.
- Observation and feature encoders.
- Model (4.6M-parameter board transformer with recurrent memory) and loader.
- `Agent` API, with an optional rules layer reproducing part of the rated trade limits.
- Self-play and fine-tuning scripts.

Weights on Hugging Face: [`GoodStartLabs/good-settler`](https://huggingface.co/GoodStartLabs/good-settler).

## Install

Requires Python 3.10+ and a C++20 compiler (Xcode command line tools on macOS, g++ 10+ or clang on Linux).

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

- The GitHub repo is private for now; the weights on Hugging Face are public.
- For weights: run `huggingface-cli login` (or set `HF_TOKEN`), or download them to a folder and point `GOODSETTLER_MODEL` at it.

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

One `Agent` can fill any number of seats. Use separate objects to mix players:

```python
from goodsettler import Agent, RandomPlayer, play_game

gs = Agent.create(rules="online")      # closest to the rated setup (see docs/rules.md)
record = play_game([gs, RandomPlayer(1), RandomPlayer(2), RandomPlayer(3)], seed=0)
print(record.winner, record.vp)
```

Own engine: `agent.act_from_observation(obs, legal_mask, seat)` takes a 1084-float observation and a boolean mask over the 286 actions (see [docs/observation.md](docs/observation.md) and [docs/actions.md](docs/actions.md)).

CLI:

```bash
good-settler-selfplay --games 10                         # four Good Settlers
good-settler-selfplay --games 20 --opponents random      # one Good Settler, three random players
python examples/selfplay_demo.py --seed 3 --rules online  # one game, with a summary of what each seat did
```

## How it plays

- `Agent.act` runs the network on the seat to act and takes the highest-scoring legal action (argmax; ties go to the lowest action id). No search.
- Each seat keeps its own recurrent state across the whole game.
- `rules=None` (default): raw policy.
- `rules="online"`: thin layer removing some legal actions — at most two trade offers per turn, no repeated offers, no offers while an opponent is close to winning, only knights before the roll, and a fixed trade partner choice. Reproduces part of the trade limits used at the peak rating. See [docs/rules.md](docs/rules.md).

## Keep training

`train/finetune.py` continues from the released weights with CPU self-play PPO:

```bash
python train/finetune.py --init GoodStartLabs/good-settler --out runs/ft1 --minutes 30
python train/finetune.py --init runs/ft1 --out runs/ft2 --opponents frozen --lr 5e-6 --minutes 60
```

- Plays batches of games with the current policy, scores seats +1 for a win and -1 for a loss, computes advantages from the value head, and takes clipped policy-gradient steps.
- Saves in the release format, so it loads the same way:

```python
agent = Agent.create("runs/ft1")
```

- `--opponents frozen`: trains one seat per game against three copies of the starting weights.
- `--resume`: continues a run.
- `python train/finetune.py --help`: lists all options. Starting point only — reward shaping, larger batches, opponent pools, or search targets are up to you.

## Documentation

- [docs/observation.md](docs/observation.md): 1084-float observation + 63 extra features (1147 inputs).
- [docs/actions.md](docs/actions.md): 286 actions and trading protocol.
- [docs/checkpoint.md](docs/checkpoint.md): `config.json`, `model.safetensors`, and architecture.
- [docs/rules.md](docs/rules.md): engine rules and online rules layer.

## Limits

- Base game only, 4 players, 10 victory points.
- Trades use the engine's structured protocol (one open offer at a time, accept or decline, no counter-offers). Good Settler trades well against bots, not human-level negotiation, and it does not chat.
- Raw argmax policy, no search: deterministic given the game, and it can repeat itself in ways a person would notice.

## Training

Trained with Good Start Labs' proprietary auto-research pipeline.

## License

Apache-2.0 for the code and the weights; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The engine in `csrc/core/`
and the board tables in `src/goodsettler/topology.py` are derived from fastCatan (MIT, Copyright (c) 2026 s1nbo)
and keep that notice ([csrc/core/LICENSE](csrc/core/LICENSE)).
