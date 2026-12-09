import json
import os

import numpy as np
import pytest
import torch

from conftest import released_weights
from goodsettler import GoodSettlerNet, ModelConfig
from goodsettler.engine import Game

HERE = os.path.dirname(__file__)


def test_parameter_count(random_net):
    assert sum(p.numel() for p in random_net.parameters()) == 4_558_735


def test_forward_shapes_and_hidden(random_net):
    obs = torch.from_numpy(np.stack([Game(seed=s).observation(0) for s in range(3)]))
    logits, value, h = random_net(obs)
    assert logits.shape == (3, 286) and value.shape == (3,) and h.shape == (3, 256)
    logits2, _, _ = random_net(obs, h)
    assert not torch.equal(logits, logits2)  # the GRU state is live


def test_save_and_load_roundtrip(tmp_path, random_net):
    random_net.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["n_parameters"] == 4_558_735 and cfg["input_dim"] == 1147
    net2 = GoodSettlerNet.from_directory(str(tmp_path))
    obs = torch.from_numpy(Game(seed=9).observation(0))[None]
    a, b = random_net(obs), net2(obs)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    assert ModelConfig.from_dict(cfg).to_dict()["n_actions"] == 286


def test_released_weights_reference():
    """Released weights reproduce recorded logits and decisions (skipped unless weights are available)."""
    net = released_weights()
    if net is None:
        pytest.skip("set GOODSETTLER_MODEL or GOODSETTLER_TEST_HF=1 to run")
    from reference import trace
    with open(os.path.join(HERE, "data", "reference_trace.json")) as f:
        ref = json.load(f)
    got = trace(net, ref["seed"], ref["decisions"])
    assert got["actions"] == ref["actions"]
    np.testing.assert_allclose(np.array(got["logits"]), np.array(ref["logits"]), atol=2e-4)
    np.testing.assert_allclose(np.array(got["values"]), np.array(ref["values"]), atol=2e-4)
