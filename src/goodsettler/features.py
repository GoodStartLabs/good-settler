"""Structural features: 63 floats derived from the 1084-float engine observation.

The network input is 1147 floats = the engine observation (1084) followed by these 63 features. They are a pure
function of the observation (no hidden information): trade-offer consequences for the seat to act, board pip
capacity, seven/robber exposure and port status. There is exactly one implementation (``_features``) used by
both the numpy and the torch entry points, so they cannot drift apart.

FEATURE LIST AND ORDER (frozen; index is the column offset past 1084)
    0   hand_synergy            (2 - dist_to_city - dist_to_settlement) / 2
    1   dist_to_city            missing city cards (2 grain + 3 ore) / 5
    2   dist_to_settlement      missing settlement cards (brick, lumber, wool, grain) / 4
    3   trade_pending           1.0 when a pending offer is visible, else 0.0
    4   post_hand_synergy       hand_synergy of the hypothetical post-trade hand
    5   post_dist_to_city       dist_to_city of that hand
    6   post_dist_to_settlement dist_to_settlement of that hand
    7   delta_hand_synergy      feature 4 minus feature 0
    8   offer_payable           1.0 when the POV seat holds what it must pay
    9   phi_dev                 dev-card potential Phi(n) / 3
    10  discard_risk            max(0, handsize - 7) / 10
    11..15  offer give bundle, count / 3 (brick lumber wool grain ore), proposer frame
    16..20  offer want bundle, count / 3, proposer frame
    21..25  board_total_pips[r]
    26..30  remaining_claimable_pips[r]
    31..35  my_current_pips[r]
    36..40  my_reachable_ceiling[r]
    41..45  port_leverage[r]
    46  hand_exposure
    47  exposure_before_my_turn
    48  discard_loss_size
    49  my_robber_attractiveness
    50  opponents_over_seven
    51  own_3to1
    52..56  own_2to1[r]
    57..61  best_bank_rate[r]
    62  marginal_port_redundancy

Features 4..8 are exactly 0.0 when no offer is pending; feature 3 disambiguates. ``FEATURE_SCHEMA`` below is the
frozen description; its sha256 (``FEATURE_SCHEMA_HASH``) is recorded in config.json and checked at load time.
See docs/observation.md for the definitions in full.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from .topology import EDGE_TO_NODE, HEX_TO_NODE, NUM_EDGES, NUM_HEXES, NUM_NODES, NUM_PORTS, PORT_TO_NODE

OBS_DIM = 1084
LEGACY_FEATURE_DIM = 21
PIP_FEATURE_DIM = 25
SEVEN_RISK_FEATURE_DIM = 5
PORT_STATUS_FEATURE_DIM = 12
V2_ADDED_FEATURE_DIM = (
    PIP_FEATURE_DIM + SEVEN_RISK_FEATURE_DIM + PORT_STATUS_FEATURE_DIM
)
FEATURE_DIM = LEGACY_FEATURE_DIM + V2_ADDED_FEATURE_DIM
INPUT_DIM = OBS_DIM + FEATURE_DIM

FEATURE_SCHEMA_VERSION = "structural-obs/v2"
FEATURE_DTYPE = "float32-le"
FEATURE_NAMES: tuple[str, ...] = (
    "hand_synergy",
    "dist_to_city",
    "dist_to_settlement",
    "trade_pending",
    "post_hand_synergy",
    "post_dist_to_city",
    "post_dist_to_settlement",
    "delta_hand_synergy",
    "offer_payable",
    "phi_dev",
    "discard_risk",
    "give_brick", "give_lumber", "give_wool", "give_grain", "give_ore",
    "want_brick", "want_lumber", "want_wool", "want_grain", "want_ore",
    "board_total_pips_brick", "board_total_pips_lumber",
    "board_total_pips_wool", "board_total_pips_grain", "board_total_pips_ore",
    "remaining_claimable_pips_brick", "remaining_claimable_pips_lumber",
    "remaining_claimable_pips_wool", "remaining_claimable_pips_grain",
    "remaining_claimable_pips_ore",
    "my_current_pips_brick", "my_current_pips_lumber", "my_current_pips_wool",
    "my_current_pips_grain", "my_current_pips_ore",
    "my_reachable_ceiling_brick", "my_reachable_ceiling_lumber",
    "my_reachable_ceiling_wool", "my_reachable_ceiling_grain",
    "my_reachable_ceiling_ore",
    "port_leverage_brick", "port_leverage_lumber", "port_leverage_wool",
    "port_leverage_grain", "port_leverage_ore",
    "hand_exposure",
    "exposure_before_my_turn",
    "discard_loss_size",
    "my_robber_attractiveness",
    "opponents_over_seven",
    "own_3to1",
    "own_2to1_brick", "own_2to1_lumber", "own_2to1_wool",
    "own_2to1_grain", "own_2to1_ore",
    "best_bank_rate_brick", "best_bank_rate_lumber", "best_bank_rate_wool",
    "best_bank_rate_grain", "best_bank_rate_ore",
    "marginal_port_redundancy",
)
FEATURE_SCHEMA = {
    "name": "structural-obs",
    "version": FEATURE_SCHEMA_VERSION,
    "dtype": FEATURE_DTYPE,
    "dimension": FEATURE_DIM,
    "obs_dim": OBS_DIM,
    "resource_order": ["brick", "lumber", "wool", "grain", "ore"],
    "features": list(FEATURE_NAMES),
    "offer_frame": "proposer",
    "post_trade_frame": "pov",
    "pip_normalization": {
        "board_total_pips": [15.0, 20.0, 20.0, 20.0, 15.0],
        "remaining_claimable_pips": [15.0] * 5,
        "my_current_pips": [90.0, 120.0, 120.0, 120.0, 90.0],
        "my_reachable_ceiling": [15.0] * 5,
        "port_leverage": "binary matching 2:1 access * my_reachable_ceiling",
    },
    "reachable_vertex_rule": {
        "setup": "any empty vertex satisfying the distance rule",
        "main": "distance-legal vertex incident to a POV road",
    },
    "seven_risk_normalization": {
        "hand_exposure": "clamp((pov_handsize - 4) / 6, 0, 1)",
        "exposure_before_my_turn": {
            "formula": "(1 - (5/6)^k) * exposure_weight",
            "opponent_rolls_k_by_current_relative_seat": {
                "before_current_roll": [0, 3, 2, 1],
                "after_current_roll": [3, 2, 1, 0],
            },
            "exposure_weight_by_hand_gate": {
                "handsize_below_7": 0.0,
                "handsize_equal_7": 0.5,
                "handsize_above_7": 1.0,
            },
        },
        "discard_loss_size": (
            "floor(pov_handsize / 2) / 10 when handsize > 7, else 0; unclipped"
        ),
        "my_robber_attractiveness": (
            "max_hex(pips * adjacent POV build units) / "
            "sum_hex(pips * adjacent POV build units); 0 when denominator is 0"
        ),
        "opponents_over_seven": "count(public opponent handsize > 7) / 3",
    },
    "port_status_normalization": {
        "ownership_source": (
            "POV settlement/city positions joined to public port types"
        ),
        "own_3to1": "binary; any POV building on a generic 3:1 port",
        "own_2to1": "five binary matching-resource ownership flags",
        "best_bank_rate": (
            "(4 - effective_rate) / 2 per resource: 4:1=0, 3:1=0.5, 2:1=1"
        ),
        "marginal_port_redundancy": (
            "binary; own generic 3:1 and reachable unowned generic 3:1, with "
            "no reachable unowned 2:1; 2:1 ranks ahead of 3:1"
        ),
    },
}
_SCHEMA_BYTES = json.dumps(
    FEATURE_SCHEMA, sort_keys=True, separators=(",", ":"), ensure_ascii=True
).encode("utf-8")
FEATURE_SCHEMA_HASH = hashlib.sha256(_SCHEMA_BYTES).hexdigest()

# Frozen observation offsets (csrc/core/obs.hpp).
POV_HANDSIZE = 1
POV_TOTAL_DEV = 2
POV_KNIGHTS_PLAYED = 3
PLAYER_HANDSIZES = slice(1, 64, 16)        # [self, +1, +2, +3]
OPPONENT_HANDSIZES = slice(17, 64, 16)    # [+1, +2, +3]
CURRENT_PLAYER_SEATS = slice(15, 64, 16)  # [self, +1, +2, +3]
SELF_RESOURCES = slice(64, 69)
TRADE_PROPOSER = slice(1057, 1062)
TRADE_PROPOSER_SEATS = slice(1057, 1061)   # [self, +1, +2, +3]; 1061 is "none"
TRADE_PROPOSER_SELF = 1057
TRADE_GIVE = slice(1062, 1067)
TRADE_WANT = slice(1067, 1072)
SELF_PORTS = slice(8, 14)
BOARD_NODES = slice(80, 512)
BOARD_EDGES = slice(512, 800)
HEX_RESOURCES = slice(800, 914)
HEX_NUMBERS = slice(914, 933)
PORT_TYPES = slice(933, 987)
PHASE = slice(1006, 1010)
SETUP_PHASES = slice(1006, 1008)
DICE_ROLL = slice(1018, 1031)  # one-hot [not rolled, unused 1, 2..12]

# Normalization divisors (namespace norm in csrc/core/obs.inl).
NORM_HAND = 25.0
NORM_DEV = 10.0
NORM_KNIGHTS = 10.0
NORM_RES = 19.0
NORM_TRADE = 19.0

# Bundle rescale: obs stores count/19; the feature divides the decoded count
# by the 3-unit bundle maximum instead, so a full bundle reads 1.0.  The
# effective gain over the raw channel is NORM_TRADE / BUNDLE_UNITS.
BUNDLE_UNITS = 3.0
BUNDLE_RESCALE = NORM_TRADE / BUNDLE_UNITS

BRICK, LUMBER, WOOL, GRAIN, ORE = 0, 1, 2, 3, 4

# Potential over dev cards accumulated, clamped at the last entry; DEV_SCALE
# keeps it on the unit scale.
PHI_DEV_TABLE: tuple[float, ...] = (
    0.0, 0.200, 0.400, 0.917, 1.591, 2.243, 2.783, 3.197, 3.513,
)
DEV_SCALE = 3.0
DISCARD_FREE_HAND = 7.0
DISCARD_SCALE = 10.0
HAND_EXPOSURE_START = 4.0
HAND_EXPOSURE_WIDTH = 6.0
SEVEN_ROLL_PROBABILITY = 1.0 / 6.0
OPPONENT_ROLLS_BEFORE_POV_PRE_ROLL: tuple[float, ...] = (0.0, 3.0, 2.0, 1.0)
OPPONENT_ROLLS_BEFORE_POV_POST_ROLL: tuple[float, ...] = (3.0, 2.0, 1.0, 0.0)
SEVEN_CUMULATIVE_PRE_ROLL: tuple[float, ...] = tuple(
    1.0 - (1.0 - SEVEN_ROLL_PROBABILITY) ** rolls
    for rolls in OPPONENT_ROLLS_BEFORE_POV_PRE_ROLL
)
SEVEN_CUMULATIVE_POST_ROLL: tuple[float, ...] = tuple(
    1.0 - (1.0 - SEVEN_ROLL_PROBABILITY) ** rolls
    for rolls in OPPONENT_ROLLS_BEFORE_POV_POST_ROLL
)
OPPONENT_COUNT = 3.0

# Pip-ceiling normalization.  See the module documentation and FEATURE_SCHEMA.
BOARD_PIP_CAPS: tuple[float, ...] = (15.0, 20.0, 20.0, 20.0, 15.0)
VERTEX_PIP_CAP = 15.0
CURRENT_PIP_CAPS: tuple[float, ...] = (90.0, 120.0, 120.0, 120.0, 90.0)



# Dense 0/1 incidence matrices built once from the fixed board graph.
_NODE_HEX = np.zeros((NUM_NODES, NUM_HEXES), dtype=np.float32)
for _hex, _nodes in enumerate(HEX_TO_NODE):
    _NODE_HEX[list(_nodes), _hex] = 1.0

_NODE_ADJACENCY = np.zeros((NUM_NODES, NUM_NODES), dtype=np.float32)
_NODE_EDGE = np.zeros((NUM_NODES, NUM_EDGES), dtype=np.float32)
for _edge, (_left, _right) in enumerate(EDGE_TO_NODE):
    _NODE_ADJACENCY[_left, _right] = 1.0
    _NODE_ADJACENCY[_right, _left] = 1.0
    _NODE_EDGE[_left, _edge] = 1.0
    _NODE_EDGE[_right, _edge] = 1.0

_NODE_PORT = np.zeros((NUM_NODES, NUM_PORTS), dtype=np.float32)
for _port, _nodes in enumerate(PORT_TO_NODE):
    _NODE_PORT[list(_nodes), _port] = 1.0


def feature_identity() -> dict[str, Any]:
    """Return the serialized identity stamped into checkpoints and receipts."""
    return {
        "feature_dim": FEATURE_DIM,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "feature_dtype": FEATURE_DTYPE,
        "obs_dim": OBS_DIM,
        "input_dim": INPUT_DIM,
    }


# --------------------------------------------------------------------------
# The single implementation.  Written against a tiny backend protocol so the
# numpy and torch entry points cannot drift apart.
# --------------------------------------------------------------------------

def _round(x, torch_mod):
    return torch_mod.round(x) if torch_mod is not None else np.rint(x)


def _floor(x, torch_mod):
    return torch_mod.floor(x) if torch_mod is not None else np.floor(x)


def _clamp_min(x, value, torch_mod):
    if torch_mod is not None:
        return torch_mod.clamp(x, min=value)
    return np.maximum(x, value)


def _stack(parts, torch_mod):
    if torch_mod is not None:
        return torch_mod.stack(parts, dim=-1)
    return np.stack(parts, axis=-1)


def _concat(parts, torch_mod):
    if torch_mod is not None:
        return torch_mod.cat(parts, dim=-1)
    return np.concatenate(parts, axis=-1)


def _constant(values, like, torch_mod):
    if torch_mod is not None:
        return torch_mod.as_tensor(values, dtype=like.dtype, device=like.device)
    return np.asarray(values, dtype=like.dtype)


def _cast_bool(values, like, torch_mod):
    return values.to(like.dtype) if torch_mod is not None else values.astype(like.dtype)


def _clamp(x, minimum, maximum, torch_mod):
    if torch_mod is not None:
        return torch_mod.clamp(x, min=minimum, max=maximum)
    return np.clip(x, minimum, maximum)


def _amax(x, axis, torch_mod):
    if torch_mod is not None:
        return torch_mod.amax(x, dim=axis)
    return np.max(x, axis=axis)


def _distances(hand, torch_mod):
    """Return ``(dist_to_city, dist_to_settlement)`` for integer hand counts.

    ``hand`` is (..., 5).  A city needs 2 grain + 3 ore; a settlement needs one
    each of grain, wool, brick, lumber.  Each shortfall sum is divided by its
    own maximum so both land in [0, 1].
    """
    brick = hand[..., BRICK]
    lumber = hand[..., LUMBER]
    wool = hand[..., WOOL]
    grain = hand[..., GRAIN]
    ore = hand[..., ORE]
    zero = 0.0
    dist_city = (
        _clamp_min(2.0 - grain, zero, torch_mod)
        + _clamp_min(3.0 - ore, zero, torch_mod)
    ) / 5.0
    dist_settlement = (
        _clamp_min(1.0 - grain, zero, torch_mod)
        + _clamp_min(1.0 - wool, zero, torch_mod)
        + _clamp_min(1.0 - brick, zero, torch_mod)
        + _clamp_min(1.0 - lumber, zero, torch_mod)
    ) / 4.0
    return dist_city, dist_settlement


def _synergy(dist_city, dist_settlement):
    return (2.0 - dist_city - dist_settlement) / 2.0


def _phi_dev(count, torch_mod):
    """Return ``PHI_DEV_TABLE[clamp(count, 0, 8)] / DEV_SCALE``.

    The engine never stores a cumulative purchase count, so the accumulation
    proxy is ``total_dev_held + knights_played``: exact for a purchase and for
    playing a knight, undercounting by one per non-knight dev card played.
    """
    top = len(PHI_DEV_TABLE) - 1
    if torch_mod is not None:
        index = torch_mod.clamp(torch_mod.round(count), 0, top).long()
        table = torch_mod.as_tensor(
            PHI_DEV_TABLE, dtype=count.dtype, device=count.device
        )
        return table[index] / DEV_SCALE
    index = np.clip(np.rint(count), 0, top).astype(np.int64)
    return np.asarray(PHI_DEV_TABLE, dtype=np.float64)[index] / DEV_SCALE


def _pip_features(obs, torch_mod):
    """Return pip features, concentration, and 12 public port-status fields."""
    resources = obs[..., HEX_RESOURCES].reshape(
        *obs.shape[:-1], NUM_HEXES, 6
    )[..., :5]
    numbers = _round(obs[..., HEX_NUMBERS] * 12.0, torch_mod)
    pips = _clamp(6.0 - abs(7.0 - numbers), 0.0, 5.0, torch_mod)
    pips = pips * _cast_bool(numbers != 7.0, obs, torch_mod)
    hex_resource_pips = resources * pips[..., None]

    node_hex = _constant(_NODE_HEX, obs, torch_mod)
    node_resource_pips = node_hex @ hex_resource_pips

    nodes = obs[..., BOARD_NODES].reshape(*obs.shape[:-1], NUM_NODES, 8)
    occupied = nodes.sum(-1) > 0.5
    occupied_float = _cast_bool(occupied, obs, torch_mod)
    adjacency = _constant(_NODE_ADJACENCY, obs, torch_mod)
    adjacent_occupied = (occupied_float @ adjacency) > 0.5
    legal = ~(occupied | adjacent_occupied)
    legal_float = _cast_bool(legal, obs, torch_mod)

    board_total = hex_resource_pips.sum(-2)
    remaining = _amax(
        node_resource_pips * legal_float[..., None], -2, torch_mod
    )

    self_units = nodes[..., 0] + 2.0 * nodes[..., 1]
    current = (node_resource_pips * self_units[..., None]).sum(-2)
    my_hex_income = pips * (self_units @ node_hex)
    my_total_income = my_hex_income.sum(-1)
    my_robber_attractiveness = (
        _amax(my_hex_income, -1, torch_mod)
        / _clamp_min(my_total_income, 1.0, torch_mod)
    )

    edges = obs[..., BOARD_EDGES].reshape(*obs.shape[:-1], NUM_EDGES, 4)
    self_roads = edges[..., 0] > 0.5
    node_edge = _constant(_NODE_EDGE, obs, torch_mod)
    road_frontier = (
        _cast_bool(self_roads, obs, torch_mod) @ node_edge.T
    ) > 0.5
    setup = obs[..., SETUP_PHASES].sum(-1) > 0.5
    reachable = legal & (setup[..., None] | road_frontier)
    reachable_float = _cast_bool(reachable, obs, torch_mod)
    ceiling = _amax(
        node_resource_pips * reachable_float[..., None], -2, torch_mod
    )

    all_port_types = obs[..., PORT_TYPES].reshape(
        *obs.shape[:-1], NUM_PORTS, 6
    )
    port_types = all_port_types[..., :5]
    node_port = _constant(_NODE_PORT, obs, torch_mod)
    port_at_node = node_port @ port_types
    reachable_specific_port = _amax(
        port_at_node * reachable_float[..., None], -2, torch_mod
    ) > 0.5
    owned_specific_port = obs[..., SELF_PORTS.start:SELF_PORTS.start + 5] > 0.5
    port_access = _cast_bool(
        reachable_specific_port | owned_specific_port, obs, torch_mod
    )

    # Decode actual ownership from buildings + public port types.  This avoids
    # trusting the redundant SELF_PORTS summary and naturally counts cities.
    all_ports_at_node = node_port @ all_port_types
    own_building = self_units > 0.5
    owned_port_types = _amax(
        all_ports_at_node * _cast_bool(own_building, obs, torch_mod)[..., None],
        -2,
        torch_mod,
    ) > 0.5
    own_2to1 = _cast_bool(owned_port_types[..., :5], obs, torch_mod)
    own_3to1 = _cast_bool(owned_port_types[..., 5], obs, torch_mod)
    # A matching 2:1 dominates a generic 3:1, which dominates the 4:1 bank.
    best_bank_rate = own_2to1 + 0.5 * own_3to1[..., None] * (1.0 - own_2to1)

    reachable_port_types = _amax(
        all_ports_at_node * reachable_float[..., None], -2, torch_mod
    ) > 0.5
    reachable_specific = reachable_port_types[..., :5].any(-1)
    reachable_generic = reachable_port_types[..., 5]
    marginal_redundancy = _cast_bool(
        (owned_port_types[..., 5] & reachable_generic & ~reachable_specific),
        obs,
        torch_mod,
    )
    port_status = _concat(
        (
            own_3to1[..., None],
            own_2to1,
            best_bank_rate,
            marginal_redundancy[..., None],
        ),
        torch_mod,
    )

    board_caps = _constant(BOARD_PIP_CAPS, obs, torch_mod)
    current_caps = _constant(CURRENT_PIP_CAPS, obs, torch_mod)
    normalized_ceiling = ceiling / VERTEX_PIP_CAP
    features = _concat(
        (
            board_total / board_caps,
            remaining / VERTEX_PIP_CAP,
            current / current_caps,
            normalized_ceiling,
            port_access * normalized_ceiling,
        ),
        torch_mod,
    )
    return features, my_robber_attractiveness, port_status


def _seven_risk_features(obs, handsize, my_robber_attractiveness, torch_mod):
    """Return five seven-risk scalars from POV and public observation fields."""
    hand_exposure = _clamp(
        (handsize - HAND_EXPOSURE_START) / HAND_EXPOSURE_WIDTH,
        0.0,
        1.0,
        torch_mod,
    )

    current_player = obs[..., CURRENT_PLAYER_SEATS]
    cumulative_pre_roll = (
        current_player * _constant(SEVEN_CUMULATIVE_PRE_ROLL, obs, torch_mod)
    ).sum(-1)
    cumulative_post_roll = (
        current_player * _constant(SEVEN_CUMULATIVE_POST_ROLL, obs, torch_mod)
    ).sum(-1)
    roll_resolved = _cast_bool(
        obs[..., DICE_ROLL.start + 1:DICE_ROLL.stop].sum(-1) > 0.5,
        obs,
        torch_mod,
    )
    cumulative_seven = (
        cumulative_pre_roll * (1.0 - roll_resolved)
        + cumulative_post_roll * roll_resolved
    )
    above_seven = _cast_bool(handsize > DISCARD_FREE_HAND, obs, torch_mod)
    at_seven = _cast_bool(handsize == DISCARD_FREE_HAND, obs, torch_mod)
    exposure_before_my_turn = cumulative_seven * (above_seven + 0.5 * at_seven)

    discard_loss_size = (
        _floor(handsize / 2.0, torch_mod) / DISCARD_SCALE * above_seven
    )
    opponent_handsizes = _round(
        obs[..., OPPONENT_HANDSIZES] * NORM_HAND, torch_mod
    )
    opponents_over_seven = (
        _cast_bool(
            opponent_handsizes > DISCARD_FREE_HAND, obs, torch_mod
        ).sum(-1)
        / OPPONENT_COUNT
    )
    return _stack(
        (
            hand_exposure,
            exposure_before_my_turn,
            discard_loss_size,
            my_robber_attractiveness,
            opponents_over_seven,
        ),
        torch_mod,
    )


def _features(obs, torch_mod):
    """Compute the (..., FEATURE_DIM) block from a (..., 1084) observation.

    ``torch_mod`` is the torch module for tensor inputs, or ``None`` for numpy.
    Leading dimensions are arbitrary, so a (B, T, 1084) trainer sequence and a
    (N, 1084) actor batch take the identical path.
    """
    hand = _round(obs[..., SELF_RESOURCES] * NORM_RES, torch_mod)
    give = _round(obs[..., TRADE_GIVE] * NORM_TRADE, torch_mod)
    want = _round(obs[..., TRADE_WANT] * NORM_TRADE, torch_mod)

    # A pending offer is one whose proposer one-hot names a seat.  Slot 1061
    # ("none") is deliberately excluded from the sum.
    pending = (obs[..., TRADE_PROPOSER_SEATS].sum(-1) > 0.5)
    self_proposes = obs[..., TRADE_PROPOSER_SELF] > 0.5
    if torch_mod is not None:
        pending = pending.to(obs.dtype)
        self_proposes = self_proposes.to(obs.dtype)
    else:
        pending = pending.astype(obs.dtype)
        self_proposes = self_proposes.astype(obs.dtype)

    # Responder: +give -want.  Proposer: -give +want.  sign is +1 / -1.
    sign = (1.0 - 2.0 * self_proposes)[..., None]
    inbound = sign * give
    outbound = sign * want
    post_hand = _clamp_min(hand + inbound - outbound, 0.0, torch_mod)

    dist_city, dist_settlement = _distances(hand, torch_mod)
    synergy = _synergy(dist_city, dist_settlement)
    post_city, post_settlement = _distances(post_hand, torch_mod)
    post_synergy = _synergy(post_city, post_settlement)

    # Payable: the POV seat holds every unit it is being asked to hand over.
    owed = _clamp_min(outbound, 0.0, torch_mod)
    payable = ((hand - owed) >= 0.0).all(-1)
    payable = (
        payable.to(obs.dtype) if torch_mod is not None else payable.astype(obs.dtype)
    )

    dev_count = (
        obs[..., POV_TOTAL_DEV] * NORM_DEV + obs[..., POV_KNIGHTS_PLAYED] * NORM_KNIGHTS
    )
    phi_dev = _phi_dev(dev_count, torch_mod)
    handsize = _round(obs[..., POV_HANDSIZE] * NORM_HAND, torch_mod)
    discard_risk = _clamp_min(handsize - DISCARD_FREE_HAND, 0.0, torch_mod) / DISCARD_SCALE

    scalars = _stack(
        (
            synergy,
            dist_city,
            dist_settlement,
            pending,
            post_synergy * pending,
            post_city * pending,
            post_settlement * pending,
            (post_synergy - synergy) * pending,
            payable * pending,
            phi_dev,
            discard_risk,
        ),
        torch_mod,
    )
    # Built from the rounded counts rather than by scaling the raw channel.
    # Both are algebraically ``count / 3``, but only this form is bit-stable
    # between the float16 shards the trainer reads and the float32 rows the
    # actor builds live -- scaling the raw channel skews the two by ~4e-4.
    bundles = _concat((give, want), torch_mod) / BUNDLE_UNITS
    pip_features, my_robber_attractiveness, port_status = _pip_features(
        obs, torch_mod
    )
    seven_risk = _seven_risk_features(
        obs, handsize, my_robber_attractiveness, torch_mod
    )
    return _concat(
        (scalars, bundles, pip_features, seven_risk, port_status), torch_mod
    )


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

def augment_numpy(obs: Any) -> np.ndarray:
    """Return the ``(..., FEATURE_DIM)`` float32 feature block for ``obs``."""
    array = np.asarray(obs, dtype=np.float32)
    if array.shape[-1] != OBS_DIM:
        raise ValueError(
            f"obs last dimension must be {OBS_DIM}, got {array.shape}; "
            "refusing to infer the observation layout"
        )
    features = _features(array.astype(np.float64), None)
    return np.ascontiguousarray(features, dtype=np.float32)


def augment_torch(obs):
    """Return the ``(..., FEATURE_DIM)`` feature block for a torch ``obs``.

    Computed in float32 regardless of the input dtype (shards are float16, and
    ``round(count / 19 * 19)`` in half precision is not reliably exact), then
    cast back so the caller can concatenate without a further conversion.
    """
    import torch

    if obs.shape[-1] != OBS_DIM:
        raise ValueError(
            f"obs last dimension must be {OBS_DIM}, got {tuple(obs.shape)}; "
            "refusing to infer the observation layout"
        )
    with torch.no_grad():
        features = _features(obs.detach().float(), torch)
    return features.to(obs.dtype)


def pack_numpy(obs: Any) -> np.ndarray:
    """Return ``(..., INPUT_DIM)``: the frozen obs with its features appended."""
    array = np.asarray(obs, dtype=np.float32)
    return np.concatenate((array, augment_numpy(array)), axis=-1)


def pack_torch(obs):
    """Return ``(..., INPUT_DIM)``: the frozen obs with its features appended (torch)."""
    import torch

    return torch.cat((obs, augment_torch(obs)), dim=-1)
