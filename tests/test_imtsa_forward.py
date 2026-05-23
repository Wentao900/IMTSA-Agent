import torch

from experiments.models.imtsa import IMTSA
from experiments.pipeline.train_loop import collate_batch


def _batch(n=2):
    items = []
    for i in range(n):
        items.append(
            {
                "x_num": torch.randn(60, 20),
                "x_txt": torch.randn(32),
                "event_count": torch.tensor(float(i % 2)),
                "is_event": torch.tensor(i % 2 == 1),
                "ticker": f"T{i}",
                "market_regime": "bull",
                "split": "train",
                "y_1d": torch.tensor(0.01),
                "y_5d": torch.tensor(0.0),
                "y_20d": torch.tensor(0.0),
                "action": torch.tensor(0),
                "r_net": torch.tensor(0.0),
            }
        )
    return collate_batch(items)


def test_imtsa_forward_shapes():
    model = IMTSA()
    out = model(_batch())
    assert out["y_hat"].shape == (2,)
    assert out["action_logits"].shape == (2, 3)
    assert out["gate"].shape == (2,)
    assert out["modality_weights"].shape == (2, 2)
