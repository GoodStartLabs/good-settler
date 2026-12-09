import numpy as np
import pytest

from goodsettler import Agent, Game, OnlineRules, RandomPlayer, play_game
from goodsettler.engine import FLAG_NONE, FLAG_TRADE_PENDING, PHASE_MAIN
from goodsettler.rules import make_rules


def test_make_rules():
    assert make_rules(None) is None and make_rules("none") is None
    assert isinstance(make_rules("online"), OnlineRules)
    with pytest.raises(ValueError):
        make_rules("bogus")


@pytest.mark.parametrize("rules", [None, "online"])
def test_agent_plays_legal_full_game(random_net, rules):
    agent = Agent(random_net, rules=rules, sample=True, seed=0)
    agent.reset()
    g = Game(seed=4)
    steps = 0
    while not g.done and steps < 6000:
        a = agent.act(g)
        assert g.is_legal(a)
        g.step(a)
        steps += 1
    assert agent.stats["decisions"] == steps


def test_act_from_observation(random_net):
    agent = Agent(random_net)
    g = Game(seed=2)
    a = agent.act_from_observation(g.observation(g.actor), g.legal_mask(), g.actor)
    assert g.legal_mask()[a]


class _Fake:
    """Minimal game stand-in for rule unit tests."""

    def __init__(self, **kw):
        self.phase, self.flag, self.current_player, self.dice_roll = PHASE_MAIN, FLAG_NONE, 0, 8
        self.turn_count, self.start_player, self.trade_proposer = 40, 0, None
        self.public_vp = np.array([5, 5, 5, 5])
        self.trade_give = np.array([1, 0, 0, 0, 0])
        self.trade_want = np.array([0, 0, 0, 1, 0])
        self.__dict__.update(kw)


def test_knight_only_before_roll():
    r = OnlineRules()
    legal = np.zeros(286, bool)
    legal[[180, 236, 237, 240, 265]] = True
    out = r.filter(_Fake(dice_roll=0), 0, legal)
    assert out[180] and out[236] and not out[237] and not out[240] and not out[265]


def test_offer_limits():
    r = OnlineRules()
    g = _Fake()
    assert r.admit(g, 0, 278) == (True, None)
    r.observe(g, 0, 278)
    g.trade_give = np.array([0, 1, 0, 0, 0])
    assert r.admit(g, 0, 278) == (True, None)
    r.observe(g, 0, 278)
    g.trade_give = np.array([0, 0, 1, 0, 0])
    assert r.admit(g, 0, 278) == (False, "offers_per_turn")
    # composing is closed for the rest of this turn
    legal = np.ones(286, bool)
    out = r.filter(g, 0, legal)
    assert not out[268:279].any() and not out[285] and out[181]
    # next own turn: the same offer is refused as a repeat, a new one is fine
    g.turn_count += 4
    g.trade_give = np.array([1, 0, 0, 0, 0])
    assert r.admit(g, 0, 278) == (False, "repeated_offer")
    g.turn_count += 4
    assert r.admit(g, 0, 278) == (True, None)
    g.public_vp = np.array([5, 8, 5, 5])
    assert r.admit(g, 0, 278) == (False, "opponent_near_win")


def test_partner_choice_prefers_non_leader():
    r = OnlineRules()
    g = _Fake(flag=FLAG_TRADE_PENDING, trade_proposer=0, public_vp=np.array([5, 7, 3, 6]))
    legal = np.zeros(286, bool)
    legal[[281 + 1, 281 + 3, 285]] = True
    out = r.filter(g, 0, legal)
    assert np.flatnonzero(out).tolist() == [281 + 3]


def test_random_players_and_summary():
    rec = play_game([RandomPlayer(seed=i) for i in range(4)], seed=8)
    assert rec.winner is not None and rec.steps > 0
