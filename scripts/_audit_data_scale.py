"""Audit dataset scale for daily-frequency training viability."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

proc = ROOT / "data" / "processed"


def main() -> None:
    print("=== prices_clean ===")
    p = pd.read_parquet(proc / "prices_clean.parquet")
    p["Date"] = pd.to_datetime(p["Date"])
    print("rows", len(p))
    print("tickers", p["ticker"].nunique(), sorted(p["ticker"].unique()))
    print("date range", p["Date"].min().date(), "->", p["Date"].max().date())
    print("trading days (union)", p["Date"].nunique())

    per = p.groupby("ticker").agg(n=("Date", "count"), d0=("Date", "min"), d1=("Date", "max"))
    per["years"] = (per["d1"] - per["d0"]).dt.days / 365.25
    print("\nPer-ticker rows (summary):")
    print(per["n"].describe())
    print("min/max rows:", int(per["n"].min()), int(per["n"].max()))

    for L in (20, 60, 120):
        cnt = sum(max(0, len(g) - L - 1) for _, g in p.groupby("ticker"))
        print(f"Effective samples L={L}, h=1d: {cnt} ({cnt/len(p):.1%} of panel rows)")

    for split, cond in [
        ("train", p["Date"] <= "2022-12-31"),
        ("val", (p["Date"] > "2022-12-31") & (p["Date"] <= "2023-12-31")),
        ("test", p["Date"] > "2023-12-31"),
    ]:
        sub = p[cond]
        print(
            f"split {split}: rows={len(sub)}, days={sub['Date'].nunique()}, "
            f"tickers={sub['ticker'].nunique()}"
        )

    print("\n=== fundamentals_clean ===")
    f = pd.read_parquet(proc / "fundamentals_clean.parquet")
    print("rows", len(f), "tickers", f["ticker"].nunique())
    print("concepts", sorted(f["concept"].unique()))
    f["filed_date"] = pd.to_datetime(f["filed_date"])
    print("filed range", f["filed_date"].min().date(), "->", f["filed_date"].max().date())
    pf = f.groupby("ticker").size()
    print("records/ticker min/median/max:", int(pf.min()), int(pf.median()), int(pf.max()))

    print("\n=== macro_clean ===")
    m = pd.read_parquet(proc / "macro_clean.parquet")
    m["Date"] = pd.to_datetime(m["Date"])
    print("rows", len(m), "cols", [c for c in m.columns if c != "Date"])
    print("date range", m["Date"].min().date(), "->", m["Date"].max().date())

    # Multimodal alignment potential
    stocks = [t for t in p["ticker"].unique() if t not in ("SPY", "QQQ", "DIA", "IWM", "XLK", "SMH")]
    has_fund = set(f["ticker"].unique())
    print("\n=== alignment ===")
    print("stocks with fundamentals:", len(has_fund & set(stocks)), "/", len(stocks))
    print("missing fundamentals:", sorted(set(stocks) - has_fund))


if __name__ == "__main__":
    main()
