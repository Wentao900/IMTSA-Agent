# Data Audit Report
## prices_clean
- Path: `D:\Personal-file\Project\111\data\processed\prices_clean.parquet`
- Rows: 216,377
- Tickers: 77
- Date range: 2015-01-02 -> 2026-05-21
- Trading days: 2863

## daily_features
- Path: `D:\Personal-file\Project\111\data\processed\daily_features.parquet`
- Rows: 91,616
- Tickers: 32
- Date range: 2015-01-02 -> 2026-05-21
- Trading days: 2863

## text_events_daily
- Path: `D:\Personal-file\Project\111\data\processed\text_events_daily.parquet`
- Rows: 97,342
- Tickers: 32
- Date range: 2015-01-02 -> 2026-05-21
- Trading days: 2863

## aligned_daily_multimodal
- Path: `D:\Personal-file\Project\111\data\processed\aligned_daily_multimodal.parquet`
- Rows: 91,616
- Tickers: 32
- Date range: 2015-01-02 -> 2026-05-21
- Trading days: 2863
- Split **train**: 64,448 rows
- Split **val**: 8,000 rows
- Split **test**: 19,168 rows

## labels_trading
- Path: `D:\Personal-file\Project\111\data\processed\labels_trading.parquet`
- Rows: 91,616
- Tickers: 32
- Date range: 2015-01-02 -> 2026-05-21
- Trading days: 2863
- Split **train**: 64,448 rows
- Split **val**: 8,000 rows
- Split **test**: 19,168 rows

## Effective training windows
- L=20 days, horizon=1d: **90,944** windows
- L=60 days, horizon=1d: **89,664** windows
- L=120 days, horizon=1d: **87,744** windows
- Rows with SEC/event text: **1,383** (1.51%)

## Split manifest
```json
{
  "universe": "core30",
  "main_tickers": [
    "AAPL",
    "MSFT",
    "AMZN",
    "NVDA",
    "META",
    "HON",
    "JPM",
    "V",
    "MA",
    "UNH",
    "KO",
    "WMT",
    "HD",
    "XOM",
    "CVX",
    "BAC",
    "GS",
    "PFE",
    "MRK",
    "INTC",
    "CSCO",
    "IBM",
    "MCD",
    "NKE",
    "DIS",
    "BA",
    "CAT",
    "TSLA",
    "CRM",
    "ORCL",
    "SPY",
    "QQQ"
  ],
  "holdout_tickers": [
    "AMD",
    "TSM",
    "AVGO",
    "NFLX",
    "ADBE",
    "QCOM",
    "TXN",
    "MU",
    "AMAT",
    "LRCX",
    "NOW",
    "PANW",
    "SHOP",
    "UBER",
    "COST"
  ],
  "train": {
    "start": "2015-01-02",
    "end": "2022-12-31"
  },
  "val": {
    "start": "2023-01-01",
    "end": "2023-12-31"
  },
  "test": {
    "start": "2024-01-01",
    "end": "2026-05-21"
  },
  "policy": "strict temporal; no shuffle; features at t use info <= t close",
  "holdout_policy": "holdout tickers excluded from train/val/test tuning"
}
```
## Universe (narrowed per literature)
- **Main (core30 + SPY/QQQ)**: 32 tickers
  - AAPL, MSFT, AMZN, NVDA, META, HON, JPM, V, MA, UNH, KO, WMT, HD, XOM, CVX, BAC, GS, PFE, MRK, INTC, CSCO, IBM, MCD, NKE, DIS, BA, CAT, TSLA, CRM, ORCL, SPY, QQQ
- **Holdout (OOS)**: 15 tickers
  - AMD, TSM, AVGO, NFLX, ADBE, QCOM, TXN, MU, AMAT, LRCX, NOW, PANW, SHOP, UBER, COST
## holdout_aligned
- Path: `D:\Personal-file\Project\111\data\processed\holdout_aligned_daily.parquet`
- Rows: 41,753
- Tickers: 15
- Date range: 2015-01-02 -> 2026-05-21
- Trading days: 2863
- Split **train**: 29,018 rows
- Split **val**: 3,750 rows
- Split **test**: 8,985 rows

