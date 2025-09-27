# factor-backtest

A monthly backtester for industry momentum on 100 years of US industry returns. It is built
around the question a backtest should answer before any other: **is this effect real, or an
artifact of how I tested it?**

## Problem

Backtests are easy to get wrong in ways that make results look better. Common causes are
using information not yet available (lookahead), ignoring trading costs, reporting the best
of many configurations as if it were the only one tried, and trusting t-statistics that
assume independent months. This repo tests a well-documented effect, industry momentum
(Moskowitz & Grinblatt, 1999), with guards against each of these, and reports how much of
the effect survives.

## Data

Kenneth R. French Data Library, *49 Industry Portfolios [Daily]*, value-weighted returns,
1926-07-01 to 2026-09-30 (26,338 days, 1,203 months after compounding).
<https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html>

The raw file is not redistributed here. `make data` downloads it and records the URL, time
and SHA-256 in `data/raw/SOURCE.txt`. All results below come from the vintage with zip
SHA-256 `b9d36d57...d00e7520` (full hash in `results/report.md`). The library is revised over
time, so a fresh download may differ slightly.

## Design

| Module | Role |
|---|---|
| `fbt/data.py` | Download with provenance; block-aware parser (percent to decimal, -99.99 and -999 to missing); daily to monthly compounding, with a month counted only if every trading day is present |
| `fbt/engine.py` | Monthly engine. Strategies see data only through a `PointInTime` view; weights decided at month t earn month t+1; costs are charged on turnover |
| `fbt/strategies.py` | Equal-weight benchmark; momentum: rank on months t-11..t-1, long top n, short bottom n |
| `fbt/metrics.py` | Annualized mean and vol, Sharpe, max drawdown, hit rate |
| `fbt/inference.py` | Newey-West t-stats, stationary block bootstrap Sharpe CIs, deflated Sharpe ratio |
| `fbt/robustness.py` | Walk-forward parameter selection; subperiod splits |
| `fbt/report.py` | Regenerates `results/report.md` and the figures |

**Lookahead guard.** The engine never hands a strategy the return panel. It hands a view that
ends at the decision date. A canary test feeds two assets that alternate +10% and -10% to a
"buy last month's winner" rule. The correct engine loses 10% every month, while an engine
that applied weights to the same month's returns would gain 10%.

## How to run

```bash
pip install -r requirements.txt   # numpy, pandas, scipy, matplotlib, pytest
make test      # 23 unit tests on synthetic data (no download)
make data      # download the Ken French file, record its SHA-256
make run       # main strategies, net of 10 bps            (~3 s)
make grid      # 16 configurations + multiple-testing      (~26 s)
make robust    # walk-forward, subperiods, cost sweep      (~16 s)
make report    # everything above -> results/report.md + figures (~1 min)
```

## Results

All numbers are from recorded runs on the vintage above, net of 10 bps per unit of turnover
unless stated. The full output is in `results/report.md`.

**Headline.** 12-1 industry momentum, long the top 10 and short the bottom 10 of 49
industries, 1927-2026 (1,190 months): **7.32% a year, volatility 15.45%, Sharpe 0.47** (0.54
before costs), Newey-West t = 4.67, max drawdown -55.8%, turnover 0.84 a month.

![wealth](results/wealth.png)

**Multiple testing.** 16 configurations were tried (lookback 3/6/9/12 months, skip 0/1,
5 or 10 per leg). Short lookbacks fail: every 3-month variant has a 95% CI that includes 0.
The best configuration (12-0, n=10) has Sharpe 0.51, but with 16 tries the expected best
Sharpe under a pure-noise null is 0.32. Its deflated Sharpe ratio is 0.953, against 1.000
if it had been the only one tried.

**Out of sample.** Choosing the configuration each year by its track record so far
(walk-forward, 1937-2026) gives Sharpe 0.50, against 0.49 for simply using the textbook 12-1
rule. Picking the in-sample best adds almost nothing once the choice has to be made in real
time.

**Stability.** The effect is concentrated in the past:

| period | Sharpe | NW t | worst month |
|---|---|---|---|
| 1927-1945 | 0.41 | 1.70 | -32.0% (1932-07) |
| 1946-1989 | 0.70 | 4.60 | -16.9% (1970-09) |
| 1990-2009 | 0.33 | 1.42 | -35.1% (2009-04) |
| 2010-2026 | 0.34 | 1.44 | -14.3% (2026-07) |

![rolling Sharpe and drawdown](results/rolling_drawdown.png)

**Costs.** Sharpe 0.54 at 0 bps, 0.38 at 25, 0.21 at 50 and -0.11 at 100. Break-even is
83 bps per unit of turnover.

**Bottom line.** Industry momentum is statistically robust over the full century. It
survives HAC standard errors, multiple testing and out-of-sample selection. Since 1990,
however, it is weaker, not significant within either 20-year window, prone to crashes
after market rebounds (2009), and sensitive to trading costs.

## Limitations

- Industry portfolios are not directly tradable. Returns assume frictionless rebalancing
  of the portfolios at the cost stated, with no shorting fees, financing or market impact.
- Turnover ignores price drift between rebalances (stated in `engine.py`).
- Sharpe ratios are not net of the risk-free rate. That is correct for the self-financing
  long-short but overstates the long-only benchmark's Sharpe.
- 37 held asset-months (mostly before 1946) had a missing next-month return because an
  industry had no constituents on some day. They are treated as 0% and counted, not hidden.
- The deflated Sharpe uses the variance across the 16 configurations as its null spread.
  Those configurations are correlated and contain real signal, so this is an approximation.
- No factor regressions (for example on Fama-French factors plus UMD), so this does not show
  whether industry momentum is distinct from stock-level momentum.

## What I learned

- **Out-of-sample selection is the honest test of a parameter search.** The best of 16
  looked better than the textbook choice in sample (0.51 vs 0.47). Making that choice in real
  time erased most of the difference.
- **Subperiods matter more than the full-sample t-stat.** A t-stat near 5 over 100 years
  hides that the last 35 years would not pass on their own.
- **Data quality problems show up as counts, if you count them.** Treating a missing day as
  "compound the rest" would have quietly invented returns. Counting held missing months made
  the issue visible and traceable to 8 industries.

## References

- Moskowitz, T. & Grinblatt, M. (1999). Do Industries Explain Momentum? *Journal of Finance* 54(4).
- Newey, W. & West, K. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3).
- Politis, D. & Romano, J. (1994). The Stationary Bootstrap. *JASA* 89(428).
- Bailey, D. & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).
- Fama/French data: Kenneth R. French Data Library.

## License

MIT for the code. See `LICENSE`. The data belongs to its providers.
