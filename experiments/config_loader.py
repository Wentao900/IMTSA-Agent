"""Load experiment YAML configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_ROOT = Path(__file__).resolve().parent


def load_yaml(name: str) -> dict[str, Any]:
    path = EXPERIMENTS_ROOT / "config" / name
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_default_config() -> dict[str, Any]:
    cfg = load_yaml("default.yaml")
    cfg["project_root"] = str(PROJECT_ROOT)
    paths = cfg.get("paths", {})
    cfg["paths"] = {k: str(resolve_path(v)) for k, v in paths.items()}
    return cfg


def load_baselines_registry() -> dict[str, dict[str, Any]]:
    data = load_yaml("baselines.yaml")
    return data.get("baselines", data)
