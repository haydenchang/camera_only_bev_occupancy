import torch
import numpy as np
from src.utils.repro import set_seed

def test_seed_determinism():
    set_seed(0)
    a = torch.randn(5)
    set_seed(0)
    b = torch.randn(5)
    assert torch.allclose(a, b)

    set_seed(1)
    c = torch.randn(5)
    assert not torch.allclose(a, c)
