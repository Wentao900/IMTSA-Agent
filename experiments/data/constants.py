"""Feature columns aligned with docs/EXPERIMENT_DATA_GUIDE.md."""

from __future__ import annotations

PRICE_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "log_ret_1d",
    "momentum_20",
    "momentum_60",
    "volatility_20",
    "volatility_60",
    "ma_gap_20",
    "ma_gap_60",
    "volume_chg_20",
    "hl_range",
    "oc_gap",
]

MACRO_FEATURES = [
    "FEDFUNDS",
    "CPIAUCSL",
    "UNRATE",
    "DGS10",
    "DGS2",
    "T10Y2Y",
    "VIXCLS",
]

NUMERIC_INPUT_COLS = PRICE_FEATURES + MACRO_FEATURES

TEXT_EMB_COLS = [f"text_emb_{i}" for i in range(32)]

TEXT_META_COLS = [
    "event_count",
    "has_10k",
    "has_10q",
    "has_8k",
    "days_since_event",
]

LABEL_COLS = ["future_ret_1d", "future_ret_5d", "future_ret_20d"]

FORBIDDEN_FEATURE_COLS = LABEL_COLS

META_COLS = ["Date", "ticker", "split", "market_regime", "spy_roll_ret"]

TRADING_COLS = [
    "action",
    "action_name",
    "r_net",
    "r_gross",
    "turnover",
    "position",
    "delta_position",
]
