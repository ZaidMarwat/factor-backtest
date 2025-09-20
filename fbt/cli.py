"""Command line: run the strategies on the downloaded data and print a markdown table.

    python -m fbt.cli run [--cost-bps 10] [--start 1931-01] [--end 2026-09]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import itertools

from . import data, engine, inference, metrics, robustness, strategies


def fmt_row(name: str, s: dict) -> str:
    return (f"| {name} | {s['months']} | {100*s['ann_mean']:.2f}% | {100*s['ann_vol']:.2f}% | "
            f"{s['sharpe']:.2f} | {100*s['max_dd']:.1f}% | {100*s['hit_rate']:.1f}% | "
            f"{s.get('turnover_per_month', float('nan')):.2f} |")


def cmd_run(args) -> None:
    monthly = data.to_monthly(data.load_industries())
    print(f"Data: {monthly.index[0]:%Y-%m} .. {monthly.index[-1]:%Y-%m}; costs {args.cost_bps} bps "
          f"per unit of turnover; window {args.start or 'all'} .. {args.end or 'all'}\n")
    print("| strategy | months | ann. mean | ann. vol | Sharpe | max DD | hit rate | turnover/mo |")
    print("|---|---|---|---|---|---|---|---|")
    for strat in (strategies.equal_weight, strategies.momentum(12, 1, 10),
                  strategies.momentum(12, 1, 10, long_only=True)):
        res = engine.run(monthly, strat, cost_bps=args.cost_bps, warmup=12, start=args.start, end=args.end)
        name = getattr(strat, "__name__", "strategy")
        print(fmt_row(f"{name} (net)", metrics.summary(res.net, res.turnover)))
        if name.startswith("mom") and not name.endswith("long"):
            print(fmt_row(f"{name} (gross)", metrics.summary(res.gross, res.turnover)))
        if res.missing_held:
            print(f"<!-- {name}: {res.missing_held} held asset-months had a missing next return -->")


GRID = list(itertools.product((3, 6, 9, 12), (0, 1), (5, 10)))  # lookback, skip, n


def cmd_grid(args) -> None:
    """Every momentum configuration we tried, with HAC t-stats, bootstrap CIs, and the
    deflated Sharpe ratio of the best one given that all 16 were tried."""
    monthly = data.to_monthly(data.load_industries())
    rows, nets = [], {}
    for lb, sk, n in GRID:
        res = engine.run(monthly, strategies.momentum(lb, sk, n), cost_bps=args.cost_bps,
                         warmup=12, start=args.start, end=args.end)
        r = res.net
        nets[(lb, sk, n)] = r
        lo, hi = inference.sharpe_ci(r, n_boot=args.n_boot, seed=1)
        rows.append((lb, sk, n, metrics.sharpe(r), lo, hi, inference.newey_west_tstat(r),
                     100 * metrics.annualized_mean(r), res.turnover.mean()))
    first = next(iter(nets.values()))
    print(f"{len(GRID)} long-short momentum configurations, net of {args.cost_bps} bps, "
          f"{first.index[0]:%Y-%m} .. {first.index[-1]:%Y-%m} ({len(first)} months)\n")
    print("| lookback | skip | n per leg | ann. mean | Sharpe | 95% CI (block bootstrap) | NW t-stat | turnover/mo |")
    print("|---|---|---|---|---|---|---|---|")
    for lb, sk, n, sr, lo, hi, t, mu, tv in rows:
        print(f"| {lb} | {sk} | {n} | {mu:.2f}% | {sr:.2f} | [{lo:.2f}, {hi:.2f}] | {t:.2f} | {tv:.2f} |")
    srs = {k: inference.per_period_sharpe(v) for k, v in nets.items()}
    best = max(srs, key=srs.get)
    var_sr = float(np.var(list(srs.values()), ddof=1))
    dsr = inference.deflated_sharpe(nets[best], len(GRID), var_sr)
    naive = inference.deflated_sharpe(nets[best], 1, 0.0)
    sr0 = inference.expected_max_sharpe(len(GRID), var_sr) * np.sqrt(12)
    print(f"\nBest by Sharpe: lookback {best[0]}, skip {best[1]}, n {best[2]} "
          f"(annualized Sharpe {srs[best] * np.sqrt(12):.2f}).")
    print(f"Expected best annualized Sharpe from {len(GRID)} tries if all were truly zero: {sr0:.2f}.")
    print(f"Probabilistic Sharpe (as if only this one was tried): {naive:.3f}. "
          f"Deflated Sharpe (accounting for {len(GRID)} tries): {dsr:.3f}.")


def cmd_robust(args) -> None:
    monthly = data.to_monthly(data.load_industries())
    gross, turn = {}, {}
    for cfg in GRID:
        res = engine.run(monthly, strategies.momentum(*cfg), cost_bps=0.0, warmup=12)
        gross[cfg], turn[cfg] = res.gross, res.turnover
    net = {k: gross[k] - args.cost_bps / 1e4 * turn[k] for k in GRID}
    fixed = net[(12, 1, 10)]

    print(f"### Walk-forward selection (expanding window, refit every 12 months, net {args.cost_bps} bps)\n")
    oos, chosen = robustness.walk_forward(net, min_history=120, refit_every=12)
    same = fixed.loc[oos.index]
    print("| series | period | Sharpe | NW t | ann. mean |")
    print("|---|---|---|---|---|")
    for name, r in (("walk-forward pick (out of sample)", oos), ("fixed 12-1, n=10 (textbook choice)", same)):
        print(f"| {name} | {r.index[0]:%Y-%m} .. {r.index[-1]:%Y-%m} | {metrics.sharpe(r):.2f} | "
              f"{inference.newey_west_tstat(r):.2f} | {100 * metrics.annualized_mean(r):.2f}% |")
    counts = chosen.map(lambda c: f"{c[0]}-{c[1]}, n={c[2]}").value_counts()
    print("\nConfigurations chosen (months held): " + ", ".join(f"{k} ({v})" for k, v in counts.items()))

    print("\n### Subperiods, fixed 12-1, n=10, net\n")
    print("| period | months | Sharpe | NW t | ann. mean | max DD | worst month |")
    print("|---|---|---|---|---|---|---|")
    for label, r in robustness.subperiods(fixed, ["1946", "1990", "2010"]):
        print(f"| {label} | {len(r)} | {metrics.sharpe(r):.2f} | {inference.newey_west_tstat(r):.2f} | "
              f"{100 * metrics.annualized_mean(r):.2f}% | {100 * metrics.max_drawdown(r):.1f}% | "
              f"{100 * r.min():.1f}% ({r.idxmin():%Y-%m}) |")

    print("\n### Cost sensitivity, fixed 12-1, n=10, full sample\n")
    print("| cost, bps per unit turnover | Sharpe | ann. mean |")
    print("|---|---|---|")
    for c in (0, 10, 25, 50, 100):
        r = gross[(12, 1, 10)] - c / 1e4 * turn[(12, 1, 10)]
        print(f"| {c} | {metrics.sharpe(r):.2f} | {100 * metrics.annualized_mean(r):.2f}% |")
    tv = turn[(12, 1, 10)].mean()
    be = gross[(12, 1, 10)].mean() / tv * 1e4
    print(f"\nBreak-even cost (net mean = 0): {be:.0f} bps per unit of turnover "
          f"(turnover {tv:.2f}/month).")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cost-bps", type=float, default=10.0)
    r.add_argument("--start")
    r.add_argument("--end")
    g = sub.add_parser("grid")
    g.add_argument("--cost-bps", type=float, default=10.0)
    g.add_argument("--start")
    g.add_argument("--end")
    g.add_argument("--n-boot", type=int, default=1000)
    rb = sub.add_parser("robust")
    rb.add_argument("--cost-bps", type=float, default=10.0)
    args = ap.parse_args()
    {"run": cmd_run, "grid": cmd_grid, "robust": cmd_robust}[args.cmd](args)


if __name__ == "__main__":
    main()
