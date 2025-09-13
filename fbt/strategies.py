"""Strategies: functions from a PointInTime view to target weights.

Industry momentum (Moskowitz & Grinblatt, 1999, "Do Industries Explain Momentum?",
Journal of Finance 54(4)): rank industries by their return over the past `lookback`
months, skipping the most recent `skip` month(s) (the classic short-term reversal
adjustment), then go long the top `n` and short the bottom `n`, equally weighted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import PointInTime


def equal_weight(view: PointInTime) -> pd.Series:
    """Benchmark: hold every tradable industry equally (long only)."""
    names = view.tradable
    return pd.Series(1.0 / len(names), index=names)


def momentum_scores(view: PointInTime, lookback: int = 12, skip: int = 1) -> pd.Series:
    """Compounded return over months t-lookback+1 .. t-skip, for industries with all of them."""
    h = view.history(lookback)
    if len(h) < lookback:
        return pd.Series(dtype=float)
    window = h.iloc[: lookback - skip] if skip else h
    scores = (1.0 + window).prod(min_count=len(window)) - 1.0
    return scores.reindex(view.tradable).dropna()


def momentum(lookback: int = 12, skip: int = 1, n: int = 10, long_only: bool = False):
    """Long the top-n industries by past return, short the bottom-n (each leg sums to 1)."""

    def strategy(view: PointInTime) -> pd.Series:
        s = momentum_scores(view, lookback, skip)
        if len(s) < 2 * n:
            return pd.Series(dtype=float)
        order = s.sort_values(kind="mergesort")  # stable: ties resolve by column order
        w = pd.Series(0.0, index=s.index)
        w[order.index[-n:]] = 1.0 / n
        if not long_only:
            w[order.index[:n]] = -1.0 / n
        return w[w != 0]

    strategy.__name__ = f"mom_{lookback}_{skip}_n{n}{'_long' if long_only else ''}"
    return strategy
