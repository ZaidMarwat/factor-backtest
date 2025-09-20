import numpy as np
import pandas as pd

from fbt import robustness


def test_walk_forward_only_uses_the_past():
    idx = pd.date_range("2000-01-31", periods=48, freq="ME")
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.001, 48)
    # A is good in years 1-2 then bad; B the reverse. With a 24-month history the first pick
    # must be A, even though B is better in the months being traded (lookahead would pick B).
    a = pd.Series(np.r_[np.full(24, 0.02), np.full(24, -0.02)] + noise, index=idx)
    b = pd.Series(np.r_[np.full(24, -0.02), np.full(24, 0.02)] + noise, index=idx)
    oos, chosen = robustness.walk_forward({"A": a, "B": b}, min_history=24, refit_every=12)
    assert (chosen.iloc[:12] == "A").all()
    assert len(oos) == 24 and oos.index[0] == idx[24]
    # At the second refit A has 24 good and 12 bad months, B 12 good and 24 bad, so A is
    # still chosen: an expanding window reacts slowly by design.
    assert (chosen.iloc[12:] == "A").all()


def test_subperiods_partition():
    idx = pd.date_range("1980-01-31", periods=480, freq="ME")
    r = pd.Series(1.0, index=idx)
    parts = robustness.subperiods(r, ["1990", "2010"])
    assert [len(p) for _, p in parts] == [120, 240, 120]
    assert sum(len(p) for _, p in parts) == len(r)
