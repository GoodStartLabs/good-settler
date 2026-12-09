import json
import os

import numpy as np
import pytest

from goodsettler.engine import (BOARD_BYTES, NUM_ACTIONS, OBS_SIZE, PHASE_ENDED, PHASE_SETUP_1, STATE_BYTES, Game)

HERE = os.path.dirname(__file__)


def test_sizes_and_reset():
    g = Game(seed=1)
    assert len(g.state_bytes) == STATE_BYTES == 384
    assert len(g.board_bytes) == BOARD_BYTES == 47
    assert g.observation().shape == (OBS_SIZE,) == (1084,)
    assert g.legal_mask().shape == (NUM_ACTIONS,) == (286,)
    assert g.phase == PHASE_SETUP_1
    assert g.legal_mask().any()


def test_same_seed_same_game():
    a, b = Game(seed=42), Game(seed=42)
    assert a.state_bytes == b.state_bytes and a.board_bytes == b.board_bytes
    assert Game(seed=43).board_bytes != a.board_bytes or Game(seed=43).state_bytes != a.state_bytes


def test_illegal_action_raises():
    g = Game(seed=3)
    illegal = int(np.flatnonzero(~g.legal_mask())[0])
    with pytest.raises(ValueError):
        g.step(illegal)


def test_stored_mask_matches_recomputed_and_copy_roundtrip():
    rng = np.random.default_rng(0)
    g = Game(seed=5)
    for _ in range(600):
        if g.done:
            break
        assert np.array_equal(g.legal_mask(), g.compute_mask())
        c = g.copy()
        r = Game.from_bytes(g.state_bytes, g.board_bytes)
        assert c.state_bytes == g.state_bytes == r.state_bytes
        assert np.array_equal(c.observation(1), g.observation(1))
        g.step(int(rng.choice(np.flatnonzero(g.legal_mask()))))


def test_random_game_finishes():
    rng = np.random.default_rng(1)
    g = Game(seed=11)
    steps = 0
    while not g.done and steps < 30000:
        g.step(int(rng.choice(g.legal_actions())))
        steps += 1
    assert g.phase == PHASE_ENDED
    assert g.winner is not None and g.vp[g.winner] >= 10


def test_golden_trajectories():
    """Bit-exact engine behaviour and observations, identical on every platform."""
    from golden import play
    with open(os.path.join(HERE, "data", "engine_golden.json")) as f:
        golden = json.load(f)
    for ref in golden:
        got = play(ref["seed"])
        assert got == ref, f"seed {ref['seed']} differs"
