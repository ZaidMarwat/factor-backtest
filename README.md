# factor-backtest

Backtesting industry momentum on 100 years of US industry returns, with the research
hygiene that separates a real effect from a backtest artifact.

Work in progress. So far: the data layer (download with provenance, parsing, monthly
compounding) and a monthly backtest engine whose strategies only see data through a
point-in-time view (`fbt/engine.py`). A lookahead canary test fails if weights are ever
applied to the same month's returns. Strategies: equal-weight benchmark and 12-1 industry
momentum (Moskowitz & Grinblatt, 1999), long-short and long-only. `make run` prints the table. `make grid` runs 16 momentum
configurations with Newey-West t-stats, block-bootstrap Sharpe CIs and the deflated Sharpe
ratio of the best one. `make robust` adds walk-forward parameter selection, subperiods
and cost sensitivity. `make report` writes `results/report.md` and two figures.

Data: Kenneth R. French Data Library, 49 Industry Portfolios (daily). Not redistributed
here. `make data` downloads it and records the file's SHA-256 in `data/raw/SOURCE.txt`.

```bash
pip install -r requirements.txt
make test
make data && make summary
```
