"""Forecasting, trading, and faithfulness metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.abs(y_true - y_pred)))


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def cumulative_return(r_net: np.ndarray) -> float:
    r = np.asarray(r_net, dtype=np.float64)
    return float(np.prod(1.0 + r) - 1.0)


def sharpe_ratio(r_net: np.ndarray, periods_per_year: int = 252) -> float:
    r = np.asarray(r_net, dtype=np.float64)
    if len(r) < 2:
        return 0.0
    std = r.std()
    if std < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * r.mean() / std)


def max_drawdown(r_net: np.ndarray) -> float:
    r = np.asarray(r_net, dtype=np.float64)
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(wealth)
    dd = (wealth - peak) / np.maximum(peak, 1e-12)
    return float(dd.min())


def modality_usage_rate(gates: np.ndarray, threshold: float = 0.5) -> float:
    g = np.asarray(gates, dtype=np.float64)
    if len(g) == 0:
        return 0.0
    return float(np.mean(g > threshold))


def faithfulness_ratio(
    delta_event: np.ndarray,
    delta_non_event: np.ndarray,
    eps: float = 1e-8,
) -> float:
    e = np.asarray(delta_event, dtype=np.float64)
    n = np.asarray(delta_non_event, dtype=np.float64)
    num = float(np.mean(np.abs(e))) if len(e) else 0.0
    den = float(np.mean(np.abs(n))) + eps
    return num / den


def diebold_mariano(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
) -> tuple[float, float]:
    """Simplified DM: returns (statistic, approximate p-value two-sided)."""
    from scipy import stats

    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    d = e1**2 - e2**2
    n = len(d)
    if n < 3:
        return 0.0, 1.0
    d_mean = d.mean()
    gamma0 = np.var(d, ddof=1)
    stat = d_mean / math.sqrt(gamma0 / n + 1e-12)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(p)


def block_bootstrap_sharpe_diff(
    r_a: np.ndarray,
    r_b: np.ndarray,
    block_size: int = 20,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap mean Sharpe difference (a - b). Returns (mean_diff, p_two_sided)."""
    rng = np.random.default_rng(seed)
    r_a = np.asarray(r_a, dtype=np.float64)
    r_b = np.asarray(r_b, dtype=np.float64)
    n = min(len(r_a), len(r_b))
    if n < block_size:
        return 0.0, 1.0

    def sharpe(x: np.ndarray) -> float:
        return sharpe_ratio(x)

    obs = sharpe(r_a[:n]) - sharpe(r_b[:n])
    diffs = []
    for _ in range(n_boot):
        idx = []
        while len(idx) < n:
            start = rng.integers(0, max(1, n - block_size + 1))
            idx.extend(range(start, min(start + block_size, n)))
        idx = np.array(idx[:n])
        diffs.append(sharpe(r_a[idx]) - sharpe(r_b[idx]))
    diffs = np.array(diffs)
    p = float(np.mean(np.abs(diffs) >= abs(obs)))
    return float(obs), p


def build_metrics_payload(
    baseline_id: str,
    split: str,
    hypothesis_ids: list[str],
    forecast: dict[str, float],
    trading: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "baseline_id": baseline_id,
        "split": split,
        "hypothesis_ids": hypothesis_ids,
        "forecast": forecast,
    }
    if trading is not None:
        payload["trading"] = trading
    if extra:
        payload["extra"] = extra
    return payload
