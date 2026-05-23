from experiments.data.dataset import fit_scaler_on_train
from experiments.data.fixtures import build_synthetic_panel, build_synthetic_splits


def test_scaler_excludes_holdout_tickers():
    df = build_synthetic_panel()
    holdout = build_synthetic_splits()["holdout_tickers"]
    scaler = fit_scaler_on_train(df, holdout_tickers=holdout)
    assert not set(scaler.fit_tickers) & set(holdout)
