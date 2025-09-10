import numpy as np
import pandas as pd
import pytest

from fbt import engine


def panel(values, start="2000-01-31"):
    idx = pd.date_range(start, periods=len(values), freq="ME")
    return pd.DataFrame(values, index=idx, columns=["A", "B"])


def winner(view: engine.PointInTime) -> pd.Series:
    """Hold whichever asset did better in the most recent month."""
    last = view.history(1).iloc[0]
    return pd.Series({last.idxmax(): 1.0})


def test_point_in_time_hides_the_future():
    r = panel(np.arange(20).reshape(10, 2) / 100)
    v = engine.PointInTime(r, r.index[4])
    assert v.history().index.max() == r.index[4]
    assert len(v.history(3)) == 3 and v.history(3).index[-1] == r.index[4]


def test_weights_earn_next_month_returns_lookahead_canary():
    # A and B alternate +10% / -10%: last month's winner is next month's loser.
    # A correct engine makes the "winner" strategy lose 10% every month. An engine with
    # lookahead (weights applied to the same month's returns) would make it gain 10%.
    rows = [[0.10, -0.10] if i % 2 == 0 else [-0.10, 0.10] for i in range(12)]
    res = engine.run(panel(rows), winner, cost_bps=0, warmup=1)
    assert len(res.gross) == 10
    assert np.allclose(res.gross.values, -0.10)


def test_costs_follow_turnover():
    rows = [[0.10, -0.10] if i % 2 == 0 else [-0.10, 0.10] for i in range(6)]
    res = engine.run(panel(rows), winner, cost_bps=50, warmup=1)
    # First trade: 0 -> 1 in one asset (turnover 1); each switch after: 1 + 1 = 2.
    assert list(res.turnover.values) == [1.0, 2.0, 2.0, 2.0]
    assert np.allclose(res.net - res.gross, -0.005 * res.turnover)


def test_weight_on_missing_asset_is_rejected():
    r = panel([[0.01, np.nan], [0.01, np.nan], [0.02, 0.03]])
    with pytest.raises(ValueError, match="no data"):
        engine.run(r, lambda v: pd.Series({"B": 1.0}), warmup=0)


def test_missing_next_return_is_counted():
    r = panel([[0.01, 0.01], [0.01, 0.02], [0.02, np.nan]])
    res = engine.run(r, lambda v: pd.Series({"B": 1.0}), warmup=1, cost_bps=0)
    assert res.missing_held == 1 and res.gross.iloc[-1] == 0.0


def test_start_and_end_window():
    r = panel(np.full((24, 2), 0.01))
    res = engine.run(r, lambda v: pd.Series({"A": 1.0}), warmup=1, start="2000-06-30", end="2000-12-31")
    assert res.gross.index[0] == pd.Timestamp("2000-07-31")
    assert res.gross.index[-1] == pd.Timestamp("2000-12-31")
