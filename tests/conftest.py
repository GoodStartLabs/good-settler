import os

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def _threads():
    torch.set_num_threads(min(4, os.cpu_count() or 1))


@pytest.fixture(scope="session")
def random_net():
    from goodsettler import GoodSettlerNet
    torch.manual_seed(0)
    return GoodSettlerNet().eval()


def released_weights():
    """Released weights if available: $GOODSETTLER_MODEL (dir or repo id), or the Hugging Face repo when
    GOODSETTLER_TEST_HF=1. Returns None to skip."""
    from goodsettler import load_model
    if os.environ.get("GOODSETTLER_MODEL") or os.environ.get("GOODSETTLER_TEST_HF") == "1":
        return load_model()
    return None
