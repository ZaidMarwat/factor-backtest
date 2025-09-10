"""Monthly rebalancing backtest engine with a point-in-time data boundary.

Timeline for each rebalance month t:
  1. The strategy sees returns up to and including month t (through `PointInTime`), and
     nothing later. This is the guard against lookahead bias.
  2. It returns target weights w_t.
  3. Those weights earn the returns of month t+1: r_{t+1} = sum_i w_t,i * R_{t+1,i}.
  4. Trading costs are charged on the change in weights: cost_bps * sum_i |w_t,i - w_{t-1,i}|.

Simplification, stated up front: turnover is measured against last month's *target* weights,
not the weights after a month of price drift. For monthly rebalancing of diversified
portfolios this understates turnover slightly; it is the convention in many academic
backtests and keeps costs easy to reason about.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


class PointInTime:
    """Read-only view of the return panel as known at the end of month `asof`."""

    def __init__(self, returns: pd.DataFrame, asof: pd.Timestamp):
        self._returns = returns
        self.asof = asof

    def history(self, periods: int | None = None) -> pd.DataFrame:
        """Returns up to and including `asof` (the last `periods` rows if given)."""
        h = self._returns.loc[: self.asof]
        return h if periods is None else h.iloc[-periods:]

    @property
    def tradable(self) -> pd.Index:
        """Assets with a return this month: the ones that exist and can be held."""
        last = self._returns.loc[self.asof]
        return last.index[last.notna()]


Strategy = Callable[[PointInTime], pd.Series]


@dataclass
class BacktestResult:
    gross: pd.Series      # portfolio return per holding month, before costs
    net: pd.Series        # after costs
    turnover: pd.Series   # sum |w_t - w_{t-1}| charged at the start of each holding month
    weights: pd.DataFrame  # weights decided at each rebalance date (index = decision month)
    missing_held: int     # held asset-months whose next return was missing (treated as 0)


def run(returns: pd.DataFrame, strategy: Strategy, cost_bps: float = 10.0,
        warmup: int = 12, start: str | None = None, end: str | None = None) -> BacktestResult:
    dates = returns.index
    first = warmup
    if start is not None:
        first = max(first, int(dates.searchsorted(pd.Timestamp(start))))
    last = len(dates) - 1 if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    prev_w = pd.Series(0.0, index=returns.columns)
    gross, net, turn, ws = {}, {}, {}, {}
    missing_held = 0
    for i in range(first, last):  # decision at dates[i], holding month dates[i+1]
        t, t1 = dates[i], dates[i + 1]
        view = PointInTime(returns, t)
        w = strategy(view).reindex(returns.columns).fillna(0.0)
        not_tradable = w.index.difference(view.tradable)
        if (w[not_tradable] != 0).any():
            raise ValueError(f"{t:%Y-%m}: strategy put weight on assets with no data: "
                             f"{list(w[not_tradable][w[not_tradable] != 0].index)}")
        nxt = returns.loc[t1]
        held_missing = (w != 0) & nxt.isna()
        missing_held += int(held_missing.sum())
        r = float((w * nxt.fillna(0.0)).sum())
        tv = float((w - prev_w).abs().sum())
        gross[t1], turn[t1], ws[t] = r, tv, w
        net[t1] = r - cost_bps / 1e4 * tv
        prev_w = w
    idx = pd.DatetimeIndex(list(gross.keys()), name="month")
    return BacktestResult(pd.Series(gross, index=idx), pd.Series(net, index=idx),
                          pd.Series(turn, index=idx), pd.DataFrame(ws).T, missing_held)
