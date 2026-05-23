import numpy as np

from experiments.metrics import faithfulness_ratio, modality_usage_rate


def test_far():
    far = faithfulness_ratio(np.array([0.5, 0.6]), np.array([0.01, 0.02]))
    assert far > 1.5


def test_mur():
    mur = modality_usage_rate(np.array([0, 0, 1, 0.6]))
    assert 0 < mur < 1
