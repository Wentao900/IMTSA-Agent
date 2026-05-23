"""Build daily text/event features from SEC filings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.io import load_settings, load_symbols, resolve_path, save_parquet


def _hash_embedding(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec
    for token in text.lower().split():
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def _load_filing_events(ticker: str, raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / f"{ticker}_filings.parquet"
    if path.exists():
        return pd.read_parquet(path)
    subs_path = raw_dir / f"{ticker}_submissions.json"
    if not subs_path.exists():
        return pd.DataFrame()
    with open(subs_path, encoding="utf-8") as f:
        subs = json.load(f)
    recent = subs.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    filing_dates = recent.get("filingDate", [])
    rows = []
    for form, filed in zip(forms, filing_dates):
        if form in ("10-K", "10-Q", "8-K"):
            rows.append({"ticker": ticker, "form": form, "filed_date": filed})
    return pd.DataFrame(rows)


def _fundamentals_events(fund_path: Path, start: str) -> pd.DataFrame:
    if not fund_path.exists():
        return pd.DataFrame()
    f = pd.read_parquet(fund_path)
    f["filed_date"] = pd.to_datetime(f["filed_date"])
    f = f[f["filed_date"] >= pd.Timestamp(start)]
    agg = (
        f.groupby(["ticker", "filed_date"])
        .apply(
            lambda x: pd.Series(
                {
                    "event_count": len(x),
                    "text_summary": "; ".join(
                        f"{r['form']}:{r['concept']}={r['value']}"
                        for _, r in x.iterrows()
                    )[:500],
                    "has_10k": int((x["form"] == "10-K").any()),
                    "has_10q": int((x["form"] == "10-Q").any()),
                    "has_8k": int((x["form"] == "8-K").any()) if "8-K" in x["form"].values else 0,
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return agg


def build_text_events_daily(
    prices_path=None,
    output_path=None,
    emb_dim: int | None = None,
) -> pd.DataFrame:
    settings = load_settings()
    emb_dim = emb_dim or settings["labels"]["text_emb_dim"]
    start = settings["data"]["start_date"]
    raw_dir = resolve_path(settings["paths"]["raw_fundamentals_dir"])
    fund_clean = resolve_path("data/processed/fundamentals_clean.parquet")

    prices_path = resolve_path(
        prices_path or "data/processed/prices_clean.parquet"
    )
    output_path = resolve_path(output_path or settings["paths"]["text_events"])

    prices = pd.read_parquet(prices_path)
    prices["Date"] = pd.to_datetime(prices["Date"])
    universe = load_symbols("main")
    prices = prices[prices["ticker"].isin(universe)].copy()
    etfs = {"SPY", "QQQ"}

    fund_events = _fundamentals_events(fund_clean, start)
    all_rows = []

    for ticker in prices["ticker"].unique():
        if ticker in etfs:
            continue
        filing = _load_filing_events(ticker, raw_dir)
        if not filing.empty:
            filing["filed_date"] = pd.to_datetime(filing["filed_date"])
            filing_agg = (
                filing.groupby(["ticker", "filed_date"])
                .agg(
                    event_count=("form", "count"),
                    text_summary=("form", lambda x: ",".join(x.astype(str))),
                    has_10k=("form", lambda x: int((x == "10-K").any())),
                    has_10q=("form", lambda x: int((x == "10-Q").any())),
                    has_8k=("form", lambda x: int((x == "8-K").any())),
                )
                .reset_index()
            )
        else:
            filing_agg = pd.DataFrame()

        ticker_fund = fund_events[fund_events["ticker"] == ticker] if not fund_events.empty else pd.DataFrame()
        events = pd.concat([filing_agg, ticker_fund], ignore_index=True)
        if events.empty:
            continue
        events = events.rename(columns={"filed_date": "Date"})
        events["Date"] = pd.to_datetime(events["Date"])
        events = events.groupby(["ticker", "Date"], as_index=False).agg(
            {
                "event_count": "sum",
                "text_summary": lambda x: " | ".join(str(v) for v in x if pd.notna(v))[:1000],
                "has_10k": "max",
                "has_10q": "max",
                "has_8k": "max",
            }
        )
        cal = prices.loc[prices["ticker"] == ticker, ["Date", "ticker"]].drop_duplicates()
        merged = cal.merge(events, on=["Date", "ticker"], how="left")
        merged["event_count"] = merged["event_count"].fillna(0).astype(int)
        merged["has_10k"] = merged["has_10k"].fillna(0).astype(int)
        merged["has_10q"] = merged["has_10q"].fillna(0).astype(int)
        merged["has_8k"] = merged["has_8k"].fillna(0).astype(int)
        merged["text_summary"] = merged["text_summary"].fillna("")
        merged["days_since_event"] = np.nan
        last = -1
        for i, row in merged.iterrows():
            if row["event_count"] > 0:
                last = 0
                merged.at[i, "days_since_event"] = 0
            elif last >= 0:
                last += 1
                merged.at[i, "days_since_event"] = last
        emb_cols = [f"text_emb_{j}" for j in range(emb_dim)]
        emb = np.vstack(
            [_hash_embedding(str(s), emb_dim) for s in merged["text_summary"]]
        )
        emb_df = pd.DataFrame(emb, columns=emb_cols, index=merged.index)
        merged = pd.concat([merged, emb_df], axis=1)
        all_rows.append(merged)

    if not all_rows:
        out = prices[["Date", "ticker"]].copy()
        out["event_count"] = 0
        out["text_summary"] = ""
    else:
        out = pd.concat(all_rows, ignore_index=True)

    for ticker in etfs:
        etf_cal = prices.loc[prices["ticker"] == ticker, ["Date", "ticker"]].drop_duplicates()
        etf_cal["event_count"] = 0
        etf_cal["text_summary"] = ""
        etf_cal["has_10k"] = 0
        etf_cal["has_10q"] = 0
        etf_cal["has_8k"] = 0
        etf_cal["days_since_event"] = np.nan
        emb_cols = [f"text_emb_{j}" for j in range(emb_dim)]
        emb = np.zeros((len(etf_cal), emb_dim), dtype=np.float32)
        etf_cal = pd.concat([etf_cal, pd.DataFrame(emb, columns=emb_cols)], axis=1)
        out = pd.concat([out, etf_cal], ignore_index=True)

    save_parquet(out, output_path)
    return out
