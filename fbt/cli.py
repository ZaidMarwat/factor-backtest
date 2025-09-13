"""Command line: run the strategies on the downloaded data and print a markdown table.

    python -m fbt.cli run [--cost-bps 10] [--start 1931-01] [--end 2026-09]
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import data, engine, metrics, strategies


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


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cost-bps", type=float, default=10.0)
    r.add_argument("--start")
    r.add_argument("--end")
    args = ap.parse_args()
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
