import numpy as np
import torch

from goodsettler import features as FT
from goodsettler.engine import Game

SCHEMA_HASH = "86f949f482b20828a65953aa25d26efdc372a06da63410661dffdb36239893e5"


def test_schema():
    assert FT.FEATURE_DIM == 63 and FT.OBS_DIM == 1084 and FT.INPUT_DIM == 1147
    assert FT.FEATURE_SCHEMA_HASH == SCHEMA_HASH
    assert len(FT.FEATURE_NAMES) == 63


def _observations(n=300, seed=21):
    rng = np.random.default_rng(seed)
    g = Game(seed=seed)
    out = []
    while len(out) < n and not g.done:
        out.append(g.observation(g.actor))
        g.step(int(rng.choice(g.legal_actions())))
    return np.stack(out)


def test_numpy_and_torch_agree():
    obs = _observations()
    f = FT.augment_numpy(obs)
    assert f.shape == (len(obs), 63)
    assert np.allclose(f, FT.augment_torch(torch.from_numpy(obs)).numpy(), atol=1e-6)
    a = FT.pack_numpy(obs)
    b = FT.pack_torch(torch.from_numpy(obs)).numpy()
    assert a.shape == (len(obs), 1147)
    assert np.array_equal(a[:, :1084], obs)
    assert np.allclose(a, b, atol=1e-6)
    assert np.isfinite(a).all()
