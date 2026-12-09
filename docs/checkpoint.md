# Checkpoint format

A Good Settler checkpoint is a directory with two files:

- `model.safetensors`: the weights, 83 float32 tensors, 4,558,735 parameters, no other content;
- `config.json`: the architecture settings.

```json
{
  "architecture": "good-settler-board-transformer",
  "obs_size": 1084,
  "feature_dim": 63,
  "input_dim": 1147,
  "feature_schema": "structural-obs/v2",
  "feature_schema_hash": "86f949f482b20828a65953aa25d26efdc372a06da63410661dffdb36239893e5",
  "n_actions": 286,
  "d_model": 192,
  "n_layers": 4,
  "n_heads": 6,
  "mlp_ratio": 4,
  "gru_hidden": 256,
  "value_hidden": 256,
  "edge_tokens": false,
  "bounded_entity_scores": true,
  "n_parameters": 4558735
}
```

`goodsettler.load_model(path_or_repo)` reads either a local directory or a Hugging Face model repo. It builds
`GoodSettlerNet(ModelConfig(**config))` and loads the tensors with `strict=True`, so a missing or extra tensor is
an error. `GoodSettlerNet.save_pretrained(dir)` writes the same two files; `train/finetune.py` uses it, so
fine-tuned checkpoints load the same way.

## Architecture

```
observation[1084] -> + 63 structural features -> 1147
  -> 78 tokens of width 192:
       54 intersections (26 inputs: 8 settlement/city channels, 6 port-type channels, 3 incident roads x 4 owners)
       19 hexes         (8 inputs: resource one-hot, number, robber)
        4 seats         (32 inputs: the 16-float player block, plus the observer's private block on its own seat)
        1 global        (141 inputs: observation 1006-1083 and the 63 structural features)
     + learned position embedding (pos)
  -> 4 pre-norm transformer layers (6 heads, MLP 768, GELU); attention bias rel_bias[50, 6]
     indexed by (token-type pair, adjacent on the board?)
  -> readout: [global, own seat, mean intersection, mean hex] -> 768 -> ReLU -> LayerNorm
  -> GRUCell(768 -> 256), one hidden state per seat, carried across the whole game
  -> c = [readout 768, GRU 256] = 1024
  -> policy_head: 286 logits
     + bounded cosine scores for entity actions: settlement/city per intersection token,
       road per edge (sum of its two intersection tokens), robber per hex token
       (queries q_settle, q_city, q_road, q_robber from c; scale logit_scale clamped to [0, 15])
  -> value_head: 1024 -> 256 -> ReLU -> 1 -> tanh (expected outcome: +1 win, -1 loss)
```

The exact token inputs are in `GoodSettlerNet.tokens` (`src/goodsettler/model.py`).

## Recurrent state

The GRU state is per seat. Start every game with `agent.reset()` (or `net.initial_hidden()`, zeros) and feed
the observations of that seat in order; the agent does this for you. Each seat's state is updated only on the
decisions that seat makes.

## Inference

The released policy is played as raw argmax over the legal actions (ties go to the lowest action id); no search.
`Agent(sample=True, temperature=t)` samples instead.
