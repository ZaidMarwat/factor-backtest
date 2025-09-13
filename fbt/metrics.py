"""Performance statistics for monthly return series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_mean(r: pd.Series) -> float:
    return float(r.mean() * 12)


def annualized_vol(r: pd.Series) -> float:
    return float(r.std(ddof=1) * np.sqrt(12))


def sharpe(r: pd.Series) -> float:
    """Annualized mean / annualized vol. For a long-short (self-financing) portfolio this is
    the Sharpe ratio. For a long-only one it is on total, not excess, returns; the risk-free
    rate is not subtracted here."""
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(12)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough fall of the compounded wealth curve, as a negative fraction."""
    wealth = (1.0 + r).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, wealth.values])[1:]
    return float((wealth.values / peak - 1.0).min())


def summary(r: pd.Series, turnover: pd.Series | None = None) -> dict:
    out = {
        "months": int(r.count()),
        "ann_mean": annualized_mean(r),
        "ann_vol": annualized_vol(r),
        "sharpe": sharpe(r),
        "max_dd": max_drawdown(r),
        "hit_rate": float((r > 0).mean()),
    }
    if turnover is not None:
        out["turnover_per_month"] = float(turnover.mean())
    return out
