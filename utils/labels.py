"""Trading labels: actions, gross/net returns, position changes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.io import load_settings, resolve_path, save_parquet


def build_trading_labels(aligned_path=None, output_path=None) -> pd.DataFrame:
    settings = load_settings()
    aligned_path = resolve_path(aligned_path or settings["paths"]["aligned_daily"])
    output_path = resolve_path(output_path or settings["paths"]["labels_trading"])

    buy_th = settings["labels"]["buy_threshold"]
    sell_th = settings["labels"]["sell_threshold"]
    cost = settings["labels"]["cost_rate"]
    slip = settings["labels"]["slippage_rate"]

    df = pd.read_parquet(aligned_path)
    df["Date"] = pd.to_datetime(df["Date"])

    rows = []
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("Date").copy()
        fr = g["future_ret_1d"]
        action = np.where(fr > buy_th, 1, np.where(fr < sell_th, 2, 0))
        g["action"] = action
        g["action_name"] = g["action"].map({0: "Hold", 1: "Buy", 2: "Sell"})
        g["label_up_1d"] = (fr > 0).astype(int)

        position = np.zeros(len(g))
        for i in range(1, len(g)):
            if action[i - 1] == 1:
                position[i] = 1
            elif action[i - 1] == 2:
                position[i] = 0
            else:
                position[i] = position[i - 1]
        g["position"] = position
        g["delta_position"] = g["position"].diff().fillna(g["position"])
        g["r_gross"] = g["position"] * g["ret_1d"]
        trade_cost = (cost + slip) * g["delta_position"].abs()
        g["r_net"] = g["r_gross"] - trade_cost
        g["turnover"] = g["delta_position"].abs()
        rows.append(g)

    out = pd.concat(rows, ignore_index=True)
    save_parquet(out, output_path)
    return out
