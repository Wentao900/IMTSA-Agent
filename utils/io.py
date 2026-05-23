"""Configuration loading and I/O helpers."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UniverseKind = Literal["main", "holdout", "all"]


def load_settings() -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    path = PROJECT_ROOT / "config" / "settings.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _resolve_env(cfg)


def _resolve_env(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _resolve_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env(v) for v in obj]
    if isinstance(obj, str):
        match = re.fullmatch(r"\$\{(\w+)\}", obj)
        if match:
            return os.getenv(match.group(1), "")
    return obj


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_symbols(kind: UniverseKind = "main") -> list[str]:
    """Return ticker list for main (core30+ETF), holdout, or combined."""
    if kind == "holdout":
        cfg = _load_yaml(PROJECT_ROOT / "config" / "symbols_holdout.yaml")
        return list(cfg.get("holdout_stocks", []))

    main_cfg = _load_yaml(PROJECT_ROOT / "config" / "symbols.yaml")
    stocks = main_cfg.get("core30_stocks", main_cfg.get("stocks", []))
    etfs = main_cfg.get("benchmark_etfs", main_cfg.get("etfs", []))
    main = list(dict.fromkeys(stocks + etfs))

    if kind == "all":
        holdout = load_symbols("holdout")
        return list(dict.fromkeys(main + holdout))
    return main


def load_all_symbols_for_download() -> list[str]:
    """Tickers to keep in raw cache (main + holdout)."""
    return load_symbols("all")


def resolve_path(relative: str) -> Path:
    return PROJECT_ROOT / relative


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_parquet(path, index=False)


def load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def append_failed(task: str, identifier: str, error: str) -> None:
    settings = load_settings()
    meta_dir = ensure_dir(resolve_path(settings["paths"]["metadata_dir"]))
    path = meta_dir / "failed_tasks.csv"
    row = pd.DataFrame(
        [{"task": task, "identifier": identifier, "error": str(error)}]
    )
    if path.exists():
        existing = pd.read_csv(path)
        row = pd.concat([existing, row], ignore_index=True)
    row.to_csv(path, index=False)


def update_clean_report(section: str, stats: dict) -> None:
    settings = load_settings()
    meta_dir = ensure_dir(resolve_path(settings["paths"]["metadata_dir"]))
    path = meta_dir / "clean_report.json"
    report: dict = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
    report[section] = stats
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
