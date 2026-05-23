import torch

from experiments.models.fusion import ConcatFusion, GatedFusion


def test_b6_gate_always_on():
    m = ConcatFusion()
    n = 4
    last = torch.randn(n, 20)
    txt = torch.randn(n, 32)
    ec = torch.zeros(n)
    _, gate = m(last, txt, ec)
    assert torch.all(gate == 1)


def test_b7_gate_zero_on_non_event():
    m = GatedFusion(gate_mode="event")
    n = 4
    last = torch.randn(n, 20)
    txt = torch.randn(n, 32)
    ec = torch.zeros(n)
    _, gate = m(last, txt, ec)
    assert torch.all(gate == 0)
