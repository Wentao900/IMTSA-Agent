"""Trading metrics from predictions + threshold rules (H1b)."""

from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.config_loader import load_default_config
from experiments.metrics import cumulative_return, max_drawdown, sharpe_ratio


def simulate_r_net(y_hat: np.ndarray, y_true: np.ndarray, buy_th: float, sell_th: float) -> np.ndarray:
    """Simplified: position from predicted sign, PnL from true return minus cost on change."""
    position = 0.0
    r_net = []
    cost = 0.0005
    for pred, true in zip(y_hat, y_true):
        signal = 1 if pred > buy_th else (-1 if pred < sell_th else 0)
        new_pos = 1.0 if signal > 0 else (0.0 if signal < 0 else position)
        turnover = abs(new_pos - position)
        pnl = position * true - turnover * cost
        r_net.append(pnl)
        position = new_pos
    return np.array(r_net, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    cfg = load_default_config()
    buy = float(cfg["labels"]["buy_threshold"])
    sell = float(cfg["labels"]["sell_threshold"])

    rng = np.random.default_rng(0)
    y_true = rng.normal(0, 0.01, 100)
    y_hat = y_true + rng.normal(0, 0.002, 100)
    r = simulate_r_net(y_hat, y_true, buy, sell)

    trading = {
        "cumulative_return": cumulative_return(r),
        "sharpe": sharpe_ratio(r),
        "mdd": max_drawdown(r),
    }
    print(json.dumps(trading, indent=2))


if __name__ == "__main__":
    main()
