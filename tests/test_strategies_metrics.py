import numpy as np
import pandas as pd
import pytest

from fbt import engine, metrics, strategies


def make_panel(n_assets=6, months=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=months, freq="ME")
    return pd.DataFrame(rng.normal(0.01, 0.05, (months, n_assets)), index=idx,
                        columns=[f"I{i}" for i in range(n_assets)])


def test_momentum_scores_skip_the_last_month():
    r = make_panel()
    view = engine.PointInTime(r, r.index[20])
    s = strategies.momentum_scores(view, lookback=12, skip=1)
    expected = (1 + r.iloc[9:20]).prod() - 1  # months t-11 .. t-1 (11 months), not month t
    pd.testing.assert_series_equal(s, expected, check_names=False)


def test_momentum_weights_long_winners_short_losers():
    r = make_panel()
    view = engine.PointInTime(r, r.index[20])
    w = strategies.momentum(12, 1, n=2)(view)
    s = strategies.momentum_scores(view).sort_values()
    assert set(w[w > 0].index) == set(s.index[-2:])
    assert set(w[w < 0].index) == set(s.index[:2])
    assert w[w > 0].sum() == pytest.approx(1.0) and w[w < 0].sum() == pytest.approx(-1.0)


def test_momentum_needs_full_history_and_enough_names():
    r = make_panel(n_assets=3)
    assert strategies.momentum(12, 1, 2)(engine.PointInTime(r, r.index[20])).empty  # 3 < 2n
    r = make_panel()
    r.iloc[15, 0] = np.nan  # I0 missing inside the window -> no score
    s = strategies.momentum_scores(engine.PointInTime(r, r.index[20]))
    assert "I0" not in s.index


def test_metrics_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20, 0.10])
    assert metrics.max_drawdown(r) == pytest.approx(-0.50)
    assert metrics.annualized_mean(r) == pytest.approx(12 * r.mean())
    assert metrics.sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(12))
    assert metrics.max_drawdown(pd.Series([0.1, 0.1])) == 0.0
    assert metrics.max_drawdown(pd.Series([-0.1])) == pytest.approx(-0.1)  # from initial wealth
