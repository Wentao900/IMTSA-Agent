"""Episode dataset: per-ticker sliding windows, no leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from experiments.data.constants import (
    FORBIDDEN_FEATURE_COLS,
    LABEL_COLS,
    NUMERIC_INPUT_COLS,
    TEXT_EMB_COLS,
    TRADING_COLS,
)
from experiments.data.scaler import TrainOnlyScaler


@dataclass
class SampleIndex:
    ticker: str
    end_row: int
    date: pd.Timestamp


class EpisodeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        lookback: int = 60,
        split: str | None = None,
        scaler: TrainOnlyScaler | None = None,
        numeric_cols: list[str] | None = None,
        context_from_full_history: bool = True,
    ) -> None:
        self.lookback = lookback
        self.numeric_cols = list(numeric_cols or NUMERIC_INPUT_COLS)
        self.text_cols = TEXT_EMB_COLS

        for col in FORBIDDEN_FEATURE_COLS:
            if col in self.numeric_cols:
                raise ValueError(f"Leakage: {col} must not be in feature columns")

        work = df.copy()
        work["Date"] = pd.to_datetime(work["Date"])

        if scaler is not None and scaler._fitted:
            work[self.numeric_cols] = scaler.transform(
                work[self.numeric_cols].astype(np.float32).values
            )

        self._frames: dict[str, pd.DataFrame] = {}
        self._indices: list[SampleIndex] = []

        for ticker, g in work.groupby("ticker", sort=False):
            g = g.sort_values("Date").reset_index(drop=True)
            self._frames[ticker] = g
            for end_row in range(lookback - 1, len(g) - 1):
                if split is not None and str(g.loc[end_row, "split"]) != split:
                    continue
                if not context_from_full_history:
                    window_split = g.iloc[end_row - lookback + 1 : end_row + 1]["split"]
                    if split is not None and not (window_split == split).all():
                        continue
                self._indices.append(
                    SampleIndex(ticker=ticker, end_row=end_row, date=g.loc[end_row, "Date"])
                )

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> dict:
        si = self._indices[idx]
        g = self._frames[si.ticker]
        start = si.end_row - self.lookback + 1
        window = g.iloc[start : si.end_row + 1]
        row = g.iloc[si.end_row]

        x_num = window[self.numeric_cols].values.astype(np.float32)
        x_txt = row[self.text_cols].values.astype(np.float32)
        event_count = float(row.get("event_count", 0))
        is_event = event_count > 0

        item = {
            "x_num": torch.from_numpy(x_num),
            "x_txt": torch.from_numpy(x_txt),
            "event_count": torch.tensor(event_count, dtype=torch.float32),
            "is_event": torch.tensor(is_event, dtype=torch.bool),
            "ticker": si.ticker,
            "date": str(row["Date"].date()),
            "split": str(row.get("split", "")),
            "market_regime": str(row.get("market_regime", "sideways")),
            "y_1d": torch.tensor(float(row["future_ret_1d"]), dtype=torch.float32),
            "y_5d": torch.tensor(float(row.get("future_ret_5d", 0.0)), dtype=torch.float32),
            "y_20d": torch.tensor(float(row.get("future_ret_20d", 0.0)), dtype=torch.float32),
            "action": torch.tensor(int(row.get("action", 0)), dtype=torch.long),
            "r_net": torch.tensor(float(row.get("r_net", 0.0)), dtype=torch.float32),
        }
        return item

    @property
    def indices(self) -> list[SampleIndex]:
        return list(self._indices)


def load_merged_panel(
    aligned_path: Path,
    labels_path: Path,
    label_extra: list[str] | None = None,
) -> pd.DataFrame:
    aligned = pd.read_parquet(aligned_path)
    labels = pd.read_parquet(labels_path)
    extra = label_extra or [c for c in TRADING_COLS if c not in aligned.columns]
    merge_cols = ["Date", "ticker"] + [c for c in extra if c in labels.columns]
    return aligned.merge(labels[merge_cols], on=["Date", "ticker"], how="left")


def fit_scaler_on_train(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    holdout_tickers: list[str] | None = None,
) -> TrainOnlyScaler:
    cols = numeric_cols or NUMERIC_INPUT_COLS
    train = df[df["split"] == "train"].copy()
    if holdout_tickers:
        train = train[~train["ticker"].isin(holdout_tickers)]
    scaler = TrainOnlyScaler()
    scaler.fit(
        train[cols].astype(np.float32).values,
        tickers=train["ticker"].tolist(),
    )
    return scaler


def iter_ticker_batches(
    dataset: EpisodeDataset, batch_size: int
) -> Iterator[list[dict]]:
    batch: list[dict] = []
    for i in range(len(dataset)):
        batch.append(dataset[i])
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
