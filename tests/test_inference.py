import math

import numpy as np
import pytest

from fbt import inference


def test_newey_west_with_zero_lags_is_the_iid_tstat_up_to_ddof():
    x = np.random.default_rng(1).normal(0.1, 1, 500)
    iid = x.mean() / (x.std(ddof=0) / math.sqrt(len(x)))
    assert inference.newey_west_tstat(x, lags=0) == pytest.approx(iid)


def test_newey_west_shrinks_t_for_positively_autocorrelated_series():
    rng = np.random.default_rng(2)
    e = rng.normal(0, 1, 2000)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, len(e)):
        x[i] = 0.6 * x[i - 1] + e[i]
    x += 0.1
    assert abs(inference.newey_west_tstat(x, lags=12)) < 0.75 * abs(inference.newey_west_tstat(x, lags=0))


def test_newey_west_size_under_the_null():
    # iid noise with zero mean: |t| > 1.96 should happen about 5% of the time.
    rng = np.random.default_rng(3)
    rej = np.mean([abs(inference.newey_west_tstat(rng.normal(0, 1, 600))) > 1.96 for _ in range(1000)])
    assert 0.03 < rej < 0.08


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(4)
    idx = inference.stationary_bootstrap(100, 5.0, rng)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() < 100
    steps = np.diff(idx)
    runs = np.mean((steps == 1) | (steps == -99))  # consecutive (with wrap-around)
    assert 0.7 < runs < 0.9  # continuation probability 1 - 1/5, plus chance restarts


def test_sharpe_ci_brackets_the_estimate():
    x = np.random.default_rng(5).normal(0.01, 0.04, 600)
    lo, hi = inference.sharpe_ci(x, n_boot=400)
    sr = x.mean() / x.std(ddof=1) * math.sqrt(12)
    assert lo < sr < hi


def test_deflated_sharpe_penalizes_more_trials():
    x = np.random.default_rng(6).normal(0.01, 0.05, 1000)
    one = inference.deflated_sharpe(x, 1, 0.0)
    many = inference.deflated_sharpe(x, 100, 0.002)
    assert 0 <= many < one <= 1
    assert inference.expected_max_sharpe(100, 0.002) > inference.expected_max_sharpe(10, 0.002) > 0


def test_deflated_sharpe_is_calibrated_on_pure_noise():
    # Pick the best of 20 zero-mean strategies; DSR > 0.95 should be rare (about 5% or less).
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(200):
        trials = rng.normal(0, 0.05, (20, 300))
        srs = trials.mean(1) / trials.std(1, ddof=1)
        best = trials[srs.argmax()]
        hits += inference.deflated_sharpe(best, 20, srs.var(ddof=1)) > 0.95
    assert hits / 200 < 0.10
