"""Statistical inference for backtest returns.

- `newey_west_tstat`: t-statistic of the mean with HAC (Newey & West, 1987) standard errors
  and Bartlett weights. Monthly strategy returns are autocorrelated (overlapping 12-month
  signals), so the plain iid t-stat overstates significance.
- `stationary_bootstrap`: Politis & Romano (1994). Resamples blocks of random (geometric)
  length to keep short-range dependence; used for a Sharpe-ratio confidence interval.
- `deflated_sharpe`: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio". The
  probability that the true Sharpe is above zero after accounting for having picked the best
  of `n_trials` configurations, and for non-normal returns.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def default_lags(t: int) -> int:
    """Common rule of thumb: floor(4 (T/100)^(2/9))."""
    return int(math.floor(4 * (t / 100.0) ** (2.0 / 9.0)))


def newey_west_tstat(r, lags: int | None = None) -> float:
    x = np.asarray(r, dtype=float)
    x = x[~np.isnan(x)]
    t = len(x)
    lags = default_lags(t) if lags is None else lags
    e = x - x.mean()
    s = e @ e / t
    for l in range(1, lags + 1):
        s += 2.0 * (1.0 - l / (lags + 1.0)) * (e[l:] @ e[:-l]) / t
    return float(x.mean() / math.sqrt(s / t))


def stationary_bootstrap(t: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of indices 0..t-1 (wrapping around), block lengths ~ Geometric(1/mean_block)."""
    idx = np.empty(t, dtype=np.int64)
    p = 1.0 / mean_block
    i = rng.integers(t)
    for k in range(t):
        if k > 0 and rng.random() < p:
            i = rng.integers(t)
        idx[k] = i
        i = (i + 1) % t
    return idx


def sharpe_ci(r, n_boot: int = 2000, mean_block: float = 6.0, level: float = 0.95,
              seed: int = 0) -> tuple[float, float]:
    """Percentile CI for the annualized Sharpe ratio from a stationary bootstrap."""
    x = np.asarray(r, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    sr = np.empty(n_boot)
    for b in range(n_boot):
        s = x[stationary_bootstrap(len(x), mean_block, rng)]
        sr[b] = s.mean() / s.std(ddof=1) * math.sqrt(12)
    a = (1 - level) / 2
    return float(np.quantile(sr, a)), float(np.quantile(sr, 1 - a))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of n_trials Sharpe estimates when every true Sharpe is zero."""
    if n_trials < 2:
        return 0.0
    z = stats.norm.ppf
    return math.sqrt(var_sr) * ((1 - EULER_GAMMA) * z(1 - 1 / n_trials)
                                + EULER_GAMMA * z(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(r, n_trials: int, var_sr_trials: float) -> float:
    """Probability (0..1) that the per-period Sharpe of `r` exceeds the best-of-n null.

    `var_sr_trials` is the variance of the per-period (not annualized) Sharpe ratios across
    all configurations tried. Skewness and kurtosis of `r` widen the standard error.
    """
    x = np.asarray(r, dtype=float)
    x = x[~np.isnan(x)]
    t = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    sr0 = expected_max_sharpe(n_trials, var_sr_trials)
    denom = math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr)
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(t - 1) / denom))


def per_period_sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std(ddof=1))
