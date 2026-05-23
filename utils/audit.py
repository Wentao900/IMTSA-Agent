"""Generate data audit report for training datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from utils.io import load_settings, load_symbols, resolve_path


def build_audit_report() -> str:
    settings = load_settings()
    paths = settings["paths"]
    symbols_main = load_symbols("main")
    symbols_holdout = load_symbols("holdout")
    L_list = settings["dataset"]["lookback_days"]

    lines = ["# Data Audit Report\n"]

    def section(name: str, path: Path) -> None:
        if not path.exists():
            lines.append(f"## {name}\n\n**MISSING** `{path}`\n")
            return
        df = pd.read_parquet(path)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            d0, d1 = df["Date"].min().date(), df["Date"].max().date()
            nd = df["Date"].nunique()
        else:
            d0 = d1 = nd = "n/a"
        nt = df["ticker"].nunique() if "ticker" in df.columns else "n/a"
        lines.append(f"## {name}\n")
        lines.append(f"- Path: `{path}`\n")
        lines.append(f"- Rows: {len(df):,}\n")
        lines.append(f"- Tickers: {nt}\n")
        lines.append(f"- Date range: {d0} -> {d1}\n")
        lines.append(f"- Trading days: {nd}\n")
        if "split" in df.columns:
            for sp in ("train", "val", "test"):
                sub = df[df["split"] == sp]
                lines.append(f"- Split **{sp}**: {len(sub):,} rows\n")
        lines.append("\n")

    section("prices_clean", resolve_path("data/processed/prices_clean.parquet"))
    section("daily_features", resolve_path(paths["daily_features"]))
    section("text_events_daily", resolve_path(paths["text_events"]))
    section("aligned_daily_multimodal", resolve_path(paths["aligned_daily"]))
    section("labels_trading", resolve_path(paths["labels_trading"]))

    aligned_path = resolve_path(paths["aligned_daily"])
    if aligned_path.exists():
        ad = pd.read_parquet(aligned_path)
        ad["Date"] = pd.to_datetime(ad["Date"])
        lines.append("## Effective training windows\n")
        for L in L_list:
            cnt = sum(max(0, len(g) - L - 1) for _, g in ad.groupby("ticker"))
            lines.append(f"- L={L} days, horizon=1d: **{cnt:,}** windows\n")
        if "event_count" in ad.columns:
            ev = (ad["event_count"] > 0).sum()
            lines.append(f"- Rows with SEC/event text: **{ev:,}** ({ev/len(ad):.2%})\n")
        lines.append("\n")

    splits_path = resolve_path(paths["splits_file"])
    if splits_path.exists():
        with open(splits_path, encoding="utf-8") as f:
            splits = json.load(f)
        lines.append("## Split manifest\n```json\n")
        lines.append(json.dumps(splits, indent=2, ensure_ascii=False))
        lines.append("\n```\n")

    lines.append("## Universe (narrowed per literature)\n")
    lines.append(f"- **Main (core30 + SPY/QQQ)**: {len(symbols_main)} tickers\n")
    lines.append(f"  - {', '.join(symbols_main)}\n")
    lines.append(f"- **Holdout (OOS)**: {len(symbols_holdout)} tickers\n")
    lines.append(f"  - {', '.join(symbols_holdout)}\n")
    holdout_path = resolve_path(paths.get("holdout_aligned", "data/processed/holdout_aligned_daily.parquet"))
    section("holdout_aligned", holdout_path)

    text = "".join(lines)
    out = resolve_path(paths["audit_report"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text
