"""Python handle on the C++ Catan engine (4 players, base game, 10 VP).

The engine is a header-only C++ core (csrc/core) compiled into ``goodsettler._engine`` and driven through ctypes.
A game is two byte buffers: the 384-byte ``GameState`` (dynamic) and the 47-byte ``BoardLayout`` (static after
reset). Everything else (legal-action mask, 1084-float observation) is computed from them by the engine.

    from goodsettler.engine import Game
    g = Game(seed=7)
    while not g.done:
        a = int(np.flatnonzero(g.legal_mask())[0])
        g.step(a)
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
from typing import Optional

import numpy as np

STATE_BYTES = 384
BOARD_BYTES = 47
OBS_SIZE = 1084
NUM_ACTIONS = 286
NUM_PLAYERS = 4
WIN_VP = 10
NO_PLAYER = 0xFF

# GameState fields, in the order the C library reports their offsets (gs_offsets).
STATE_FIELDS = (
    "node", "edge", "robber_hex", "dice_roll", "turn_count", "trade_compose_count", "phase", "flag",
    "start_player", "player_resources", "player_dev", "player_dev_bought_this_turn", "player_vp",
    "player_ports", "player_knights_played", "player_road_length", "player_settlement_count",
    "player_city_count", "player_road_count", "longest_road_owner", "largest_army_owner", "dev_card_played",
    "current_player", "discarding_player", "free_roads_remaining", "player_handsize", "player_total_dev",
    "player_vp_without_dev", "player_discard_remaining", "bank", "dev_deck", "trade_give", "trade_want",
    "trade_response", "trade_proposer", "trade_turn_owner", "rng", "action_mask", "road_node_member",
)

# Phase / flag enums (csrc/core/state.hpp).
PHASE_SETUP_1, PHASE_SETUP_2, PHASE_MAIN, PHASE_ENDED = 0, 1, 2, 3
(FLAG_NONE, FLAG_DISCARD, FLAG_MOVE_ROBBER, FLAG_STEAL, FLAG_YEAR_OF_PLENTY, FLAG_MONOPOLY, FLAG_PLACE_ROAD,
 FLAG_TRADE_PENDING) = range(8)

RESOURCES = ("brick", "lumber", "wool", "grain", "ore")
DEV_CARDS = ("knight", "victory_point", "road_building", "year_of_plenty", "monopoly")


def _library_path() -> str:
    override = os.environ.get("GOODSETTLER_ENGINE_LIB")
    if override:
        return override
    spec = importlib.util.find_spec("goodsettler._engine")
    if spec is None or not spec.origin:
        raise ImportError("goodsettler._engine is not built; install the package with `pip install .`")
    return spec.origin


class _Lib:
    _instance: Optional["_Lib"] = None

    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        lib.gs_sizes.argtypes = [ctypes.POINTER(ctypes.c_int)] * 4
        lib.gs_reset.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        lib.gs_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        lib.gs_mask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.gs_obs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_void_p]
        lib.gs_offsets.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.gs_offsets.restype = ctypes.c_int
        sizes = [ctypes.c_int() for _ in range(4)]
        lib.gs_sizes(*[ctypes.byref(x) for x in sizes])
        got = tuple(x.value for x in sizes)
        if got != (STATE_BYTES, BOARD_BYTES, OBS_SIZE, NUM_ACTIONS):
            raise RuntimeError(f"engine ABI mismatch: sizes {got}")
        offs = np.zeros(len(STATE_FIELDS), dtype=np.int32)
        n = lib.gs_offsets(offs.ctypes.data, len(STATE_FIELDS))
        if n != len(STATE_FIELDS):
            raise RuntimeError(f"engine ABI mismatch: {n} state fields, expected {len(STATE_FIELDS)}")
        self.offsets = {k: int(v) for k, v in zip(STATE_FIELDS, offs)}
        self.lib = lib

    @classmethod
    def get(cls) -> "_Lib":
        if cls._instance is None:
            cls._instance = cls(_library_path())
        return cls._instance


def _aligned(nbytes: int, align: int = 64) -> np.ndarray:
    raw = np.zeros(nbytes + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off:off + nbytes]


class Game:
    """One 4-player game. ``seed`` fixes the board, the start player, the dice and the dev deck."""

    def __init__(self, seed: Optional[int] = None):
        self._lib = _Lib.get()
        self.O = self._lib.offsets
        self._state = _aligned(STATE_BYTES)
        self._board = _aligned(BOARD_BYTES)
        self._obs = np.zeros(OBS_SIZE, dtype=np.float32)
        self._words = np.zeros(5, dtype=np.uint64)
        self._reward = ctypes.c_float()
        self._done = ctypes.c_uint8()
        self.seed = None
        self.reset(seed if seed is not None else int.from_bytes(os.urandom(8), "little"))

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int) -> "Game":
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self._state[:] = 0
        self._board[:] = 0
        self._lib.lib.gs_reset(self._state.ctypes.data, self._board.ctypes.data, ctypes.c_uint64(self.seed))
        return self

    def step(self, action: int) -> bool:
        """Apply one action. The caller must pass a legal action (see ``legal_mask``). Returns ``done``."""
        a = int(action)
        if not (0 <= a < NUM_ACTIONS) or not self.is_legal(a):
            raise ValueError(f"illegal action {a} for player {self.actor}")
        self._lib.lib.gs_step(self._state.ctypes.data, self._board.ctypes.data, a,
                              ctypes.byref(self._reward), ctypes.byref(self._done))
        return bool(self._done.value) or self.done

    def copy(self) -> "Game":
        g = Game.__new__(Game)
        g._lib, g.O, g.seed = self._lib, self.O, self.seed
        g._state, g._board = _aligned(STATE_BYTES), _aligned(BOARD_BYTES)
        g._state[:] = self._state
        g._board[:] = self._board
        g._obs = np.zeros(OBS_SIZE, dtype=np.float32)
        g._words = np.zeros(5, dtype=np.uint64)
        g._reward, g._done = ctypes.c_float(), ctypes.c_uint8()
        return g

    @property
    def state_bytes(self) -> bytes:
        return self._state.tobytes()

    @property
    def board_bytes(self) -> bytes:
        return self._board.tobytes()

    @classmethod
    def from_bytes(cls, state: bytes, board: bytes) -> "Game":
        g = cls.__new__(cls)
        g._lib = _Lib.get()
        g.O, g.seed = g._lib.offsets, None
        g._state, g._board = _aligned(STATE_BYTES), _aligned(BOARD_BYTES)
        g._state[:] = np.frombuffer(bytes(state), dtype=np.uint8)
        g._board[:] = np.frombuffer(bytes(board), dtype=np.uint8)
        g._obs = np.zeros(OBS_SIZE, dtype=np.float32)
        g._words = np.zeros(5, dtype=np.uint64)
        g._reward, g._done = ctypes.c_float(), ctypes.c_uint8()
        return g

    # ------------------------------------------------------------------ engine views
    def legal_mask(self) -> np.ndarray:
        """bool[286]: the engine's legal-action mask for the player to act."""
        words = np.frombuffer(self._state[self.O["action_mask"]:self.O["action_mask"] + 40].tobytes(), dtype=np.uint64)
        return np.unpackbits(words.view(np.uint8), bitorder="little")[:NUM_ACTIONS].astype(bool)

    def compute_mask(self) -> np.ndarray:
        """bool[286] recomputed from scratch (equal to ``legal_mask``; kept for checks)."""
        self._lib.lib.gs_mask(self._state.ctypes.data, self._board.ctypes.data, self._words.ctypes.data)
        return np.unpackbits(self._words.view(np.uint8), bitorder="little")[:NUM_ACTIONS].astype(bool)

    def legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.legal_mask())

    def is_legal(self, action: int) -> bool:
        a = int(action)
        word = int(self._state[self.O["action_mask"] + 8 * (a // 64):self.O["action_mask"] + 8 * (a // 64) + 8]
                   .view(np.uint64)[0])
        return bool((word >> (a % 64)) & 1)

    def observation(self, pov: Optional[int] = None) -> np.ndarray:
        """float32[1084] observation from seat ``pov`` (default: the player to act). Returns a fresh array."""
        p = self.actor if pov is None else int(pov)
        self._lib.lib.gs_obs(self._state.ctypes.data, self._board.ctypes.data, ctypes.c_uint8(p),
                             self._obs.ctypes.data)
        return self._obs.copy()

    # ------------------------------------------------------------------ state fields
    def _u8(self, key: str, n: int = 1) -> np.ndarray:
        o = self.O[key]
        return self._state[o:o + n].astype(np.int64)

    @property
    def phase(self) -> int:
        return int(self._state[self.O["phase"]])

    @property
    def flag(self) -> int:
        return int(self._state[self.O["flag"]])

    @property
    def done(self) -> bool:
        return self.phase == PHASE_ENDED

    @property
    def current_player(self) -> int:
        return int(self._state[self.O["current_player"]])

    @property
    def actor(self) -> int:
        """The seat that must act now (the discarding player while discards are owed)."""
        if self.flag == FLAG_DISCARD:
            return int(self._state[self.O["discarding_player"]])
        return self.current_player

    @property
    def turn_count(self) -> int:
        o = self.O["turn_count"]
        return int(self._state[o]) | (int(self._state[o + 1]) << 8)

    @property
    def start_player(self) -> int:
        return int(self._state[self.O["start_player"]])

    @property
    def dice_roll(self) -> int:
        return int(self._state[self.O["dice_roll"]])

    @property
    def vp(self) -> np.ndarray:
        """True victory points per seat (includes hidden VP cards)."""
        return self._u8("player_vp", 4)

    @property
    def public_vp(self) -> np.ndarray:
        """Victory points visible to everyone (hidden VP cards excluded)."""
        return self._u8("player_vp_without_dev", 4)

    @property
    def winner(self) -> Optional[int]:
        if not self.done:
            return None
        vp = self.vp
        best = int(np.argmax(vp))
        return best if vp[best] >= WIN_VP else None

    @property
    def resources(self) -> np.ndarray:
        """int[4,5] resource hands (brick, lumber, wool, grain, ore). Private information: agents never read it."""
        return self._u8("player_resources", 20).reshape(4, 5)

    @property
    def handsize(self) -> np.ndarray:
        return self._u8("player_handsize", 4)

    @property
    def dev_cards(self) -> np.ndarray:
        return self._u8("player_dev", 20).reshape(4, 5)

    @property
    def knights_played(self) -> np.ndarray:
        return self._u8("player_knights_played", 4)

    @property
    def road_length(self) -> np.ndarray:
        return self._u8("player_road_length", 4)

    @property
    def longest_road_owner(self) -> Optional[int]:
        v = int(self._state[self.O["longest_road_owner"]])
        return None if v == NO_PLAYER else v

    @property
    def largest_army_owner(self) -> Optional[int]:
        v = int(self._state[self.O["largest_army_owner"]])
        return None if v == NO_PLAYER else v

    @property
    def trade_proposer(self) -> Optional[int]:
        v = int(self._state[self.O["trade_proposer"]])
        return None if v == NO_PLAYER else v

    @property
    def trade_give(self) -> np.ndarray:
        return self._u8("trade_give", 5)

    @property
    def trade_want(self) -> np.ndarray:
        return self._u8("trade_want", 5)

    @property
    def trade_responses(self) -> np.ndarray:
        """int[4] response of each seat to the open offer: 0 pending, 1 accept, 2 decline, 3 proposer."""
        packed = int(self._state[self.O["trade_response"]])
        return np.array([(packed >> (2 * p)) & 0x3 for p in range(NUM_PLAYERS)], dtype=np.int64)

    @property
    def dev_card_played(self) -> bool:
        """True once the current player has played a development card this turn."""
        return bool(self._state[self.O["dev_card_played"]])

    @property
    def nodes(self) -> np.ndarray:
        """uint8[54]: bits 0-1 level (1 settlement, 2 city), bits 2-3 owner."""
        return self._u8("node", 54)

    @property
    def edges(self) -> np.ndarray:
        """uint8[72] road owners (engine encoding; see docs/observation.md)."""
        return self._u8("edge", 72)

    @property
    def board(self) -> dict:
        b = self._board
        return {"hex_resource": b[0:19].astype(int).tolist(), "hex_number": b[19:38].astype(int).tolist(),
                "port_type": b[38:47].astype(int).tolist()}

    def __repr__(self) -> str:
        return (f"Game(seed={self.seed}, phase={self.phase}, flag={self.flag}, turn={self.turn_count}, "
                f"actor={self.actor}, vp={self.vp.tolist()})")
