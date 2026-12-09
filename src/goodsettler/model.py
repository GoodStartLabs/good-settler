"""The Good Settler network: a board transformer with a GRU memory, policy logits over 286 actions and a value.

Input: the 1084-float engine observation (``goodsettler.engine.Game.observation``). The 63 structural features
(``goodsettler.features``) are appended inside ``forward`` so callers pass the raw observation.

Tokens: 54 intersections (settlement/city channels + port incidence + the 3 incident roads), 19 hexes, 4 seats and
1 global token (game state, trade scratch and the structural features) = 78 tokens of width ``d``. Attention
carries the board graph as a learned additive bias per (token-type pair, adjacent?) relation. A pooled readout
feeds a GRU cell (state carried per seat across the whole game); the policy head scores every action, and
entity actions (settle/city per intersection, road per edge, robber per hex) add a bounded cosine score between
their own token and a query from the GRU output.

    forward(obs[B,1084], hidden[B,256]) -> (logits[B,286], value[B], hidden[B,256])
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from . import features as FT
from . import topology as T

ARCHITECTURE = "good-settler-board-transformer"
OBS_SIZE = FT.OBS_DIM
INPUT_DIM = FT.INPUT_DIM


@dataclass
class ModelConfig:
    architecture: str = ARCHITECTURE
    obs_size: int = FT.OBS_DIM
    feature_dim: int = FT.FEATURE_DIM
    input_dim: int = FT.INPUT_DIM
    feature_schema: str = FT.FEATURE_SCHEMA_VERSION
    feature_schema_hash: str = FT.FEATURE_SCHEMA_HASH
    n_actions: int = 286
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    mlp_ratio: int = 4
    gru_hidden: int = 256
    value_hidden: int = 256
    edge_tokens: bool = False
    bounded_entity_scores: bool = True
    n_parameters: Optional[int] = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        extra = {k: v for k, v in d.items() if k not in cls.__dataclass_fields__}
        cfg = cls(**known)
        cfg.extra.update(extra)
        return cfg

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["extra"]:
            d.pop("extra")
        return d


class GoodSettlerNet(nn.Module):
    N_NODE, N_EDGE, N_HEX, N_PORT, N_SEAT = 54, 72, 19, 9, 4
    # observation offsets (docs/observation.md)
    O_PLAYERS, O_SELF, O_NODES, O_EDGES, O_HEXRES, O_HEXNUM, O_PORTS, O_ROBBER, O_GAME, O_TRADE = (
        0, 64, 80, 512, 800, 914, 933, 987, 1006, 1057)
    CHUNK = 2048  # rows per attention pass (bounds the [B,H,L,L] score tensor)

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        cfg = config or ModelConfig()
        self.config = cfg
        if cfg.feature_schema_hash != FT.FEATURE_SCHEMA_HASH:
            raise ValueError("feature schema hash in config does not match goodsettler.features")
        if cfg.input_dim != FT.OBS_DIM + cfg.feature_dim:
            raise ValueError(f"input_dim {cfg.input_dim} != {FT.OBS_DIM} + feature_dim {cfg.feature_dim}")
        d, heads = cfg.d_model, cfg.n_heads
        self.input_dim, self.gru_hidden, self.d, self.heads = cfg.input_dim, cfg.gru_hidden, d, heads
        self.n_actions = cfg.n_actions
        self.edge_tokens = cfg.edge_tokens
        self.bounded = cfg.bounded_entity_scores
        if self.bounded:  # entity score = cos(token, query) * scale, scale learned and clamped to [0, 15]
            self.logit_scale = nn.Parameter(torch.full((4,), 5.0))
        n_edge_tok = self.N_EDGE if self.edge_tokens else 0
        self.n_tok = self.N_NODE + n_edge_tok + self.N_HEX + self.N_SEAT + 1

        node_edges = torch.full((self.N_NODE, 3), self.N_EDGE, dtype=torch.long)
        fill = [0] * self.N_NODE
        for e, (a, b) in enumerate(T.EDGE_TO_NODE):
            for n in (a, b):
                node_edges[n, fill[n]] = e
                fill[n] += 1
        self.register_buffer("node_edges", node_edges, persistent=False)
        self.register_buffer("edge_nodes", torch.tensor(T.EDGE_TO_NODE, dtype=torch.long), persistent=False)
        inc = torch.zeros(self.N_NODE, self.N_PORT)
        for p, nodes in enumerate(T.PORT_TO_NODE):
            for n in nodes:
                if n != T.NO_NODE:
                    inc[n, p] = 1.0
        self.register_buffer("node_port_inc", inc, persistent=False)

        self.in_node = nn.Linear(8 + 6 + (0 if self.edge_tokens else 12), d)
        self.in_edge = nn.Linear(4, d) if self.edge_tokens else None
        self.in_hex = nn.Linear(6 + 1 + 1, d)
        self.in_seat = nn.Linear(16 + 16, d)
        self.in_global = nn.Linear(cfg.input_dim - FT.OBS_DIM + 51 + 27, d)
        self.pos = nn.Parameter(torch.randn(self.n_tok, d) * 0.02)

        # relation classes: 5x5 token-type pairs x {not adjacent, adjacent}
        types = torch.cat([torch.full((self.N_NODE,), 0), torch.full((n_edge_tok,), 1), torch.full((self.N_HEX,), 2),
                           torch.full((self.N_SEAT,), 3), torch.full((1,), 4)])
        rel = (types[:, None] * 5 + types[None, :]) * 2
        adjacent = torch.zeros(self.n_tok, self.n_tok, dtype=torch.bool)
        o_node, o_edge, o_hex = 0, self.N_NODE, self.N_NODE + n_edge_tok
        for e, (a, b) in enumerate(T.EDGE_TO_NODE):
            if self.edge_tokens:
                for n in (a, b):
                    adjacent[o_edge + e, o_node + n] = adjacent[o_node + n, o_edge + e] = True
            adjacent[o_node + a, o_node + b] = adjacent[o_node + b, o_node + a] = True
        for h, nodes in enumerate(T.HEX_TO_NODE):
            for n in nodes:
                adjacent[o_hex + h, o_node + n] = adjacent[o_node + n, o_hex + h] = True
            for h2, nodes2 in enumerate(T.HEX_TO_NODE):
                if h2 != h and set(nodes) & set(nodes2):
                    adjacent[o_hex + h, o_hex + h2] = True
        self.register_buffer("rel", rel + adjacent.long(), persistent=False)
        self.rel_bias = nn.Parameter(torch.zeros(50, heads))

        self.layers = nn.ModuleList()
        for _ in range(cfg.n_layers):
            self.layers.append(nn.ModuleDict({
                "ln1": nn.LayerNorm(d), "qkv": nn.Linear(d, 3 * d), "proj": nn.Linear(d, d),
                "ln2": nn.LayerNorm(d), "ff1": nn.Linear(d, cfg.mlp_ratio * d),
                "ff2": nn.Linear(cfg.mlp_ratio * d, d)}))
        self.out_norm = nn.LayerNorm(d)
        width = 4 * d
        self.readout = nn.Linear((5 if self.edge_tokens else 4) * d, width)
        self.read_norm = nn.LayerNorm(width)
        self.gru = nn.GRUCell(width, cfg.gru_hidden)
        head_in = width + cfg.gru_hidden
        self.policy_head = nn.Linear(head_in, cfg.n_actions)
        self.q_settle, self.q_city, self.q_road, self.q_robber = (nn.Linear(head_in, d) for _ in range(4))
        self.value_head = nn.Sequential(
            nn.Linear(head_in, cfg.value_hidden), nn.ReLU(), nn.Linear(cfg.value_hidden, 1), nn.Tanh())
        for blk in self.layers:  # residual branches start small
            blk["proj"].weight.data.mul_(0.1)
            blk["ff2"].weight.data.mul_(0.1)

    # ------------------------------------------------------------------ helpers
    def initial_hidden(self, batch_size: int = 1, device=None, dtype=torch.float32) -> torch.Tensor:
        return torch.zeros((int(batch_size), self.gru_hidden), device=device, dtype=dtype)

    def pack(self, obs: torch.Tensor) -> torch.Tensor:
        """[..., 1084] -> [..., 1147] (appends the structural features). Rows already 1147 wide pass through."""
        width = int(obs.shape[-1])
        if width == FT.OBS_DIM:
            return FT.pack_torch(obs)[..., :self.input_dim]
        if width == self.input_dim:
            return obs
        raise ValueError(f"observation width {width}; expected {FT.OBS_DIM} or {self.input_dim}")

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        o = x[:, :FT.OBS_DIM]
        nodes = o[:, self.O_NODES:self.O_EDGES].view(B, self.N_NODE, 8)
        ports = o[:, self.O_PORTS:self.O_ROBBER].view(B, self.N_PORT, 6)
        node_port = torch.einsum("np,bpc->bnc", self.node_port_inc, ports)
        edges = o[:, self.O_EDGES:self.O_HEXRES].view(B, self.N_EDGE, 4)
        if self.edge_tokens:
            t_node = self.in_node(torch.cat([nodes, node_port], -1))
            t_edge = self.in_edge(edges)
        else:  # roads folded into their endpoint intersections: 3 incident edge slots x 4 owner channels
            epad = torch.cat([edges, torch.zeros(B, 1, 4, dtype=x.dtype, device=x.device)], 1)
            inc = epad[:, self.node_edges].reshape(B, self.N_NODE, 12)
            t_node = self.in_node(torch.cat([nodes, node_port, inc], -1))
            t_edge = t_node[:, :0]
        hexres = o[:, self.O_HEXRES:self.O_HEXNUM].view(B, self.N_HEX, 6)
        hexnum = o[:, self.O_HEXNUM:self.O_PORTS].view(B, self.N_HEX, 1)
        robber = o[:, self.O_ROBBER:self.O_GAME].view(B, self.N_HEX, 1)
        t_hex = self.in_hex(torch.cat([hexres, hexnum, robber], -1))
        seats = o[:, self.O_PLAYERS:self.O_SELF].view(B, self.N_SEAT, 16)
        priv = torch.zeros(B, self.N_SEAT, 16, dtype=x.dtype, device=x.device)
        priv = torch.cat([o[:, self.O_SELF:self.O_NODES].view(B, 1, 16), priv[:, 1:]], 1)
        t_seat = self.in_seat(torch.cat([seats, priv], -1))
        t_glob = self.in_global(torch.cat([o[:, self.O_GAME:], x[:, FT.OBS_DIM:]], -1)).unsqueeze(1)
        return torch.cat([t_node, t_edge, t_hex, t_seat, t_glob], 1) + self.pos

    def encode(self, t: torch.Tensor) -> torch.Tensor:
        B = t.shape[0]
        bias = self.rel_bias[self.rel].permute(2, 0, 1).unsqueeze(0).to(t.dtype)  # [1,H,L,L]
        H, dh = self.heads, self.d // self.heads
        for blk in self.layers:
            q, k, v = blk["qkv"](blk["ln1"](t)).view(B, self.n_tok, 3, H, dh).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            t = t + blk["proj"](a.transpose(1, 2).reshape(B, self.n_tok, self.d))
            t = t + blk["ff2"](F.gelu(blk["ff1"](blk["ln2"](t))))
        return self.out_norm(t)

    # ------------------------------------------------------------------ forward
    def forward(self, obs: torch.Tensor, hidden: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.pack(obs)
        B = x.shape[0]
        if hidden is None:
            hidden = self.initial_hidden(B, device=x.device, dtype=x.dtype)
        t = self.tokens(x)
        if B > self.CHUNK:
            t = torch.cat([self.encode(t[i:i + self.CHUNK]) for i in range(0, B, self.CHUNK)], 0)
        else:
            t = self.encode(t)
        n_e = self.N_EDGE if self.edge_tokens else 0
        o_e, o_h, o_s = self.N_NODE, self.N_NODE + n_e, self.N_NODE + n_e + self.N_HEX
        t_node, t_hex, t_self, t_glob = t[:, :o_e], t[:, o_h:o_s], t[:, o_s], t[:, -1]
        if self.edge_tokens:
            t_edge = t[:, o_e:o_h]
            pooled = [t_glob, t_self, t_node.mean(1), t_edge.mean(1), t_hex.mean(1)]
        else:  # an edge is the sum of its two endpoint tokens
            t_edge = t_node[:, self.edge_nodes[:, 0]] + t_node[:, self.edge_nodes[:, 1]]
            pooled = [t_glob, t_self, t_node.mean(1), t_hex.mean(1)]
        z = self.read_norm(torch.relu(self.readout(torch.cat(pooled, -1))))
        h = self.gru(z, hidden)
        c = torch.cat([z, h], -1)
        logits = self.policy_head(c)
        if self.bounded:
            sc = self.logit_scale.clamp(0.0, 15.0)

            def score(tok, q, k):
                return torch.einsum("bnd,bd->bn", F.normalize(tok, dim=-1), F.normalize(q, dim=-1)) * sc[k]
            ent = torch.cat([score(t_node, self.q_settle(c), 0), score(t_node, self.q_city(c), 1),
                             score(t_edge, self.q_road(c), 2)], -1)
            rob = score(t_hex, self.q_robber(c), 3)
        else:
            s = 1.0 / (self.d ** 0.5)
            ent = torch.cat([
                torch.einsum("bnd,bd->bn", t_node, self.q_settle(c)) * s,
                torch.einsum("bnd,bd->bn", t_node, self.q_city(c)) * s,
                torch.einsum("bnd,bd->bn", t_edge, self.q_road(c)) * s], -1)
            rob = torch.einsum("bnd,bd->bn", t_hex, self.q_robber(c)) * s
        logits = torch.cat([logits[:, :180] + ent, logits[:, 180:187], logits[:, 187:206] + rob, logits[:, 206:]], -1)
        return logits, self.value_head(c)[:, 0], h

    # ------------------------------------------------------------------ persistence
    def save_pretrained(self, directory: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(directory, exist_ok=True)
        state = {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}
        save_file(state, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
        cfg = self.config.to_dict()
        cfg["n_parameters"] = int(sum(p.numel() for p in self.parameters()))
        with open(os.path.join(directory, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2, sort_keys=False)
            f.write("\n")

    @classmethod
    def from_directory(cls, directory: str, device: str = "cpu") -> "GoodSettlerNet":
        from safetensors.torch import load_file

        with open(os.path.join(directory, "config.json")) as f:
            cfg = ModelConfig.from_dict(json.load(f))
        if cfg.architecture != ARCHITECTURE:
            raise ValueError(f"unknown architecture {cfg.architecture!r}")
        net = cls(cfg)
        net.load_state_dict(load_file(os.path.join(directory, "model.safetensors"), device="cpu"), strict=True)
        net.eval()
        return net.to(device)


DEFAULT_REPO = "GoodStartLabs/good-settler"


def load_model(path_or_repo: Optional[str] = None, device: str = "cpu", revision: Optional[str] = None,
               token: Optional[str] = None) -> GoodSettlerNet:
    """Load Good Settler from a local directory (config.json + model.safetensors) or a Hugging Face model repo.

    With no argument, uses $GOODSETTLER_MODEL if set, else downloads ``GoodStartLabs/good-settler``.
    """
    src = path_or_repo or os.environ.get("GOODSETTLER_MODEL") or DEFAULT_REPO
    if os.path.isdir(src):
        return GoodSettlerNet.from_directory(src, device=device)
    from huggingface_hub import snapshot_download

    local = snapshot_download(repo_id=src, revision=revision, token=token,
                              allow_patterns=["config.json", "model.safetensors"])
    return GoodSettlerNet.from_directory(local, device=device)
