"""SEC EDGAR download and parse utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

from utils.io import append_failed, ensure_dir, load_settings, resolve_path, save_parquet

SEC_BASE = "https://data.sec.gov"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


class RateLimiter:
    def __init__(self, per_sec: float):
        self.min_interval = 1.0 / per_sec
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.monotonic()


def _headers(user_agent: str) -> dict[str, str]:
    if not user_agent or user_agent.startswith("${"):
        raise ValueError(
            "SEC_USER_AGENT not set. Copy .env.example to .env and set SEC_USER_AGENT."
        )
    return {
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
    }


def fetch_json(url: str, headers: dict, limiter: RateLimiter) -> dict:
    limiter.wait()
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()
    return resp.json()


def build_ticker_cik_map(headers: dict, limiter: RateLimiter) -> pd.DataFrame:
    limiter.wait()
    resp = requests.get(TICKERS_URL, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    rows = []
    for entry in data.values():
        ticker = str(entry.get("ticker", "")).upper()
        cik = str(entry.get("cik_str", entry.get("cik", ""))).zfill(10)
        title = entry.get("title", "")
        if ticker:
            rows.append({"ticker": ticker, "cik": cik, "title": title})
    return pd.DataFrame(rows).drop_duplicates(subset=["ticker"])


def lookup_cik(ticker: str, map_df: pd.DataFrame) -> str | None:
    row = map_df[map_df["ticker"] == ticker.upper()]
    if row.empty:
        return None
    return row.iloc[0]["cik"]


def download_company_facts(cik: str, headers: dict, limiter: RateLimiter) -> dict:
    url = f"{SEC_BASE}/api/xbrl/companyfacts/CIK{cik}.json"
    return fetch_json(url, headers, limiter)


def download_submissions(cik: str, headers: dict, limiter: RateLimiter) -> dict:
    url = f"{SEC_BASE}/submissions/CIK{cik}.json"
    return fetch_json(url, headers, limiter)


def _concept_aliases(concept: str) -> list[str]:
    aliases = {
        "Revenues": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
        "NetIncomeLoss": ["NetIncomeLoss", "ProfitLoss"],
        "EarningsPerShareBasic": ["EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted"],
    }
    return aliases.get(concept, [concept])


def parse_company_facts(ticker: str, cik: str, facts: dict, concepts: list[str]) -> pd.DataFrame:
    rows = []
    taxonomies = ["us-gaap", "ifrs-full", "dei"]
    facts_root = facts.get("facts", {})

    for taxonomy in taxonomies:
        taxonomy_facts = facts_root.get(taxonomy, {})
        if not taxonomy_facts:
            continue
        for concept in concepts:
            for alias in _concept_aliases(concept):
                if alias not in taxonomy_facts:
                    continue
                units = taxonomy_facts[alias].get("units", {})
                for unit, entries in units.items():
                    for entry in entries:
                        rows.append(
                            {
                                "ticker": ticker,
                                "cik": cik,
                                "concept": concept,
                                "unit": unit,
                                "value": entry.get("val"),
                                "end_date": entry.get("end"),
                                "filed_date": entry.get("filed"),
                                "form": entry.get("form"),
                                "fy": entry.get("fy"),
                                "fp": entry.get("fp"),
                            }
                        )
                break
    return pd.DataFrame(rows)


def parse_filings(ticker: str, cik: str, submissions: dict) -> pd.DataFrame:
    recent = submissions.get("filings", {}).get("recent", {})
    if not recent:
        return pd.DataFrame()
    forms = recent.get("form", [])
    filing_dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    rows = []
    for form, filed, report in zip(forms, filing_dates, report_dates):
        if form not in ("10-K", "10-Q"):
            continue
        rows.append(
            {
                "ticker": ticker,
                "cik": cik,
                "form": form,
                "filed_date": filed,
                "end_date": report,
            }
        )
    return pd.DataFrame(rows)


def download_all(symbols: list[str] | None = None) -> list[str]:
    settings = load_settings()
    if symbols is None:
        from utils.io import load_symbols

        symbols = load_symbols()

    user_agent = settings["sec"]["user_agent"]
    headers = _headers(user_agent)
    limiter = RateLimiter(settings["sec"]["rate_limit_per_sec"])
    concepts = settings["sec"]["concepts"]

    raw_dir = ensure_dir(resolve_path(settings["paths"]["raw_fundamentals_dir"]))
    meta_dir = ensure_dir(resolve_path(settings["paths"]["metadata_dir"]))

    map_df = build_ticker_cik_map(headers, limiter)
    save_parquet(map_df, meta_dir / "ticker_cik_map.parquet")

    failed: list[str] = []
    all_facts: list[pd.DataFrame] = []

    for ticker in symbols:
        cik = lookup_cik(ticker, map_df)
        if cik is None:
            failed.append(ticker)
            append_failed("download_sec", ticker, "CIK not found")
            continue
        try:
            facts = download_company_facts(cik, headers, limiter)
            subs = download_submissions(cik, headers, limiter)

            facts_path = raw_dir / f"{ticker}_companyfacts.json"
            subs_path = raw_dir / f"{ticker}_submissions.json"
            with open(facts_path, "w", encoding="utf-8") as f:
                json.dump(facts, f)
            with open(subs_path, "w", encoding="utf-8") as f:
                json.dump(subs, f)

            df_facts = parse_company_facts(ticker, cik, facts, concepts)
            df_filings = parse_filings(ticker, cik, subs)
            if not df_facts.empty:
                all_facts.append(df_facts)
            if not df_filings.empty:
                save_parquet(df_filings, raw_dir / f"{ticker}_filings.parquet")
        except Exception as e:
            failed.append(ticker)
            append_failed("download_sec", ticker, str(e))

    if all_facts:
        combined = pd.concat(all_facts, ignore_index=True)
        save_parquet(combined, raw_dir / "_fundamentals_staging.parquet")

    return failed
