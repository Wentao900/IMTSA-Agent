from experiments.data.constants import FORBIDDEN_FEATURE_COLS, NUMERIC_INPUT_COLS
from experiments.data.dataset import EpisodeDataset, fit_scaler_on_train
from experiments.data.fixtures import build_synthetic_panel


def test_no_future_cols_in_features():
    for col in FORBIDDEN_FEATURE_COLS:
        assert col not in NUMERIC_INPUT_COLS


def test_dataset_builds(synthetic_df):
    scaler = fit_scaler_on_train(synthetic_df)
    ds = EpisodeDataset(synthetic_df, lookback=20, split="train", scaler=scaler)
    assert len(ds) > 0
    item = ds[0]
    assert item["x_num"].shape[0] == 20
    assert item["x_num"].shape[1] == len(NUMERIC_INPUT_COLS)
