"""Out-of-sample and robustness checks.

`walk_forward` answers "would I have picked a good configuration at the time?". Every
`refit_every` months it picks the configuration with the best Sharpe over all months
realized so far (an expanding window), then holds it for the next block. The resulting
return series is genuinely out of sample with respect to the choice of parameters.
"""
from __future__ import annotations

import pandas as pd


def walk_forward(returns_by_config: dict, min_history: int = 120,
                 refit_every: int = 12) -> tuple[pd.Series, pd.Series]:
    """Return (oos returns, chosen config per month). Inputs share one monthly index."""
    panel = pd.DataFrame({k: v for k, v in returns_by_config.items()})
    keys = list(returns_by_config)
    oos, chosen = {}, {}
    for start in range(min_history, len(panel), refit_every):
        past = panel.iloc[:start]  # months strictly before the block being traded
        sr = past.mean() / past.std(ddof=1)
        pick = keys[int(sr.values.argmax())]
        for t in panel.index[start:start + refit_every]:
            oos[t] = panel.at[t, pick]
            chosen[t] = pick
    idx = pd.DatetimeIndex(list(oos), name="month")
    return pd.Series(oos, index=idx), pd.Series(chosen, index=idx)


def subperiods(r: pd.Series, edges: list[str]) -> list[tuple[str, pd.Series]]:
    """Split at the given year boundaries, e.g. ["1946", "1990", "2010"]."""
    bounds = [r.index[0]] + [pd.Timestamp(f"{e}-01-01") for e in edges] + [r.index[-1] + pd.Timedelta(days=1)]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        part = r[(r.index >= a) & (r.index < b)]
        if len(part):
            out.append((f"{part.index[0]:%Y-%m} .. {part.index[-1]:%Y-%m}", part))
    return out
