"""Optional rules layer: extra restrictions on top of the engine's legal actions.

The engine implements the game. A rules layer only removes legal actions; it never adds one, so an agent with a
rules layer can still only play legal moves. ``Agent(rules=...)`` accepts ``None`` (default, the raw policy),
``"online"`` or a ``RuleSet`` instance.

``"online"`` reproduces, in part, the setup under which Good Settler played its rated online games. It ports the
game-logic rules of that setup to the engine's 286 actions:

1. Offer limits (player-to-player trades the agent opens):
   - at most 2 offers per own turn;
   - an offer with the same give/want bundles as one made on this turn or the previous own turn is refused;
   - no offer while any opponent shows 8 or more public victory points (two from winning);
   - once an offer is refused, composing offers (actions 268-278, and 285 while composing) is closed for the
     rest of that turn.
2. Before the dice roll, the only development card that may be played is the knight.
3. When opponents accept the agent's offer, the trade is executed (the offer is not cancelled) with an
   accepting player below 7 public victory points if there is one, then by table order from the start player.

Rules of the online setup that depend on the online client rather than on the game (counter-offers, turn clocks,
pacing, message handling) are not part of this layer. See docs/rules.md.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np

from .engine import FLAG_NONE, FLAG_TRADE_PENDING, NUM_ACTIONS, PHASE_MAIN, WIN_VP

# Action ids (see docs/actions.md).
PLAY_KNIGHT = 236
PLAY_ROAD_BUILDING = 237
PLAY_MONOPOLY_END = 268          # exclusive end of 263-267
TRADE_ADD_GIVE = 268
TRADE_OPEN = 278
TRADE_CONFIRM = 281
TRADE_CANCEL = 285


class RuleSet:
    """Base class. ``filter`` narrows the legal mask before the choice; ``admit`` may refuse the chosen action
    (the agent then removes it and chooses again); ``observe`` sees the final action."""

    name = "none"

    def reset(self) -> None:
        pass

    def filter(self, game, seat: int, legal: np.ndarray) -> np.ndarray:
        return legal

    def admit(self, game, seat: int, action: int) -> Tuple[bool, Optional[str]]:
        return True, None

    def observe(self, game, seat: int, action: int) -> None:
        pass


class OnlineRules(RuleSet):
    """A partial port of the rated online setup's trade limits (see the module docstring)."""

    name = "online"

    def __init__(self, offers_per_turn: int = 2, repeat_window_turns: int = 4, leader_vp: int = 7,
                 near_win_margin: int = 2, win_vp: int = WIN_VP):
        self.offers_per_turn = int(offers_per_turn)
        self.repeat_window_turns = int(repeat_window_turns)
        self.leader_vp = int(leader_vp)
        self.near_win_margin = int(near_win_margin)
        self.win_vp = int(win_vp)
        self.reset()

    def reset(self) -> None:
        self.offers: Dict[Tuple[int, int], int] = {}                # (seat, turn) -> offers opened
        self.signatures: Dict[Tuple[int, tuple, tuple], int] = {}   # (seat, give, want) -> turn last opened
        self.closed_turn: Dict[int, int] = {}                       # seat -> turn whose composing is closed
        self.refused: Dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _own_idle_turn(game, seat: int) -> bool:
        return game.phase == PHASE_MAIN and game.flag == FLAG_NONE and game.current_player == seat

    @staticmethod
    def _signature(game) -> Tuple[tuple, tuple]:
        return tuple(int(v) for v in game.trade_give), tuple(int(v) for v in game.trade_want)

    def offer_refusal(self, game, seat: int) -> Optional[str]:
        """Why an offer opened now by ``seat`` would be refused, or None."""
        turn = game.turn_count
        public = game.public_vp
        if any(int(public[p]) >= self.win_vp - self.near_win_margin for p in range(4) if p != seat):
            return "opponent_near_win"
        if self.offers.get((seat, turn), 0) >= self.offers_per_turn:
            return "offers_per_turn"
        give, want = self._signature(game)
        last = self.signatures.get((seat, give, want))
        if last is not None and turn - last <= self.repeat_window_turns:
            return "repeated_offer"
        return None

    # ------------------------------------------------------------------ RuleSet
    def filter(self, game, seat: int, legal: np.ndarray) -> np.ndarray:
        out = np.array(legal, dtype=bool, copy=True)
        if self._own_idle_turn(game, seat):
            if game.dice_roll == 0:
                out[PLAY_ROAD_BUILDING:PLAY_MONOPOLY_END] = False      # knight only before the roll
            elif self.closed_turn.get(seat) == game.turn_count:
                out[TRADE_ADD_GIVE:TRADE_OPEN + 1] = False
                out[TRADE_CANCEL] = False
        elif (game.phase == PHASE_MAIN and game.flag == FLAG_TRADE_PENDING
              and game.current_player == seat and game.trade_proposer == seat):
            acceptors = [p for p in range(4) if p != seat and out[TRADE_CONFIRM + p]]
            if acceptors:
                public = game.public_vp
                start = game.start_player
                best = min(acceptors, key=lambda p: (int(public[p]) >= self.leader_vp, (p - start) % 4))
                out[:] = False
                out[TRADE_CONFIRM + best] = True
        return out

    def admit(self, game, seat: int, action: int) -> Tuple[bool, Optional[str]]:
        if action != TRADE_OPEN:
            return True, None
        reason = self.offer_refusal(game, seat)
        if reason is not None:
            self.closed_turn[seat] = game.turn_count
            self.refused[reason] = self.refused.get(reason, 0) + 1
            return False, reason
        return True, None

    def observe(self, game, seat: int, action: int) -> None:
        if action == TRADE_OPEN:
            turn = game.turn_count
            self.offers[(seat, turn)] = self.offers.get((seat, turn), 0) + 1
            give, want = self._signature(game)
            self.signatures[(seat, give, want)] = turn


RULESETS = {"online": OnlineRules}


def make_rules(rules: Union[None, str, RuleSet]) -> Optional[RuleSet]:
    """``None``/``"none"`` -> no rules layer; ``"online"`` -> ``OnlineRules()``; a ``RuleSet`` is used as is."""
    if rules is None or rules == "none":
        return None
    if isinstance(rules, RuleSet):
        return rules
    if isinstance(rules, str) and rules in RULESETS:
        return RULESETS[rules]()
    raise ValueError(f"unknown rules {rules!r}; expected None, 'online' or a RuleSet")


__all__ = ["RuleSet", "OnlineRules", "make_rules", "NUM_ACTIONS"]
