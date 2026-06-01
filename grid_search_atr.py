"""
Grid search ATR target values on ADX-filtered strategy (6-month data).
ATR stop fixed at 2.0x; target swept across [1.5, 2.0, 2.5, 3.0].
"""

import pandas as pd
import numpy as np
import warnings

from backtest_es_signals import add_indicators, generate_signals, backtest_strategy, calculate_atr
from run_filter_comparison import calculate_adx, load_data

warnings.filterwarnings("ignore")

ATR_STOP    = 2.0
ATR_TARGETS = [1.5, 2.0, 2.5, 3.0]


def apply_adx_filter(df):
    df = generate_signals(df)
    ranging = df["adx50"] < 25
    df.loc[~ranging, "buy_signal"]  = 0
    df.loc[~ranging, "sell_signal"] = 0
    return df


def run(df, atr_target):
    d = apply_adx_filter(df.copy())
    d = backtest_strategy(d, atr_stop=ATR_STOP, atr_target=atr_target)

    pnl    = d["net_portfolio"].iloc[-1] - 100_000
    bh     = d["buy_hold_capital"].iloc[-1] - 100_000
    exits  = d[d["trade_action"].str.contains("EXIT", na=False)]
    n      = len(exits)
    wins   = (exits["trade_pnl"] > 0).sum()
    wr     = wins / n * 100 if n > 0 else 0.0
    dd     = (d["net_portfolio"] - d["net_portfolio"].cummax()).min()

    # average win / average loss
    avg_w  = exits.loc[exits["trade_pnl"] > 0, "trade_pnl"].mean() if wins > 0 else 0
    avg_l  = exits.loc[exits["trade_pnl"] < 0, "trade_pnl"].mean() if (n - wins) > 0 else 0
    rr     = abs(avg_w / avg_l) if avg_l != 0 else float("inf")

    return dict(pnl=pnl, bh=bh, trades=n, wr=wr, dd=dd, avg_w=avg_w, avg_l=avg_l, rr=rr, beats=pnl > bh)


DATASETS = [
    ("6-Month  (Dec 10 2025 - May 27 2026)", "ES_202609_5min_6mo.csv"),
    ("1-Year   (Jul 28 2025 - May 27 2026)", "ES_202609_5min_1yr.csv"),
]


def print_results(label, results, bh):
    print()
    print("=" * 90)
    print(f"ADX REGIME GATE -- ATR TARGET SWEEP  [{label}]  (stop fixed at {ATR_STOP}x)")
    print(f"B&H benchmark: ${bh:,.0f}")
    print("=" * 90)
    hdr = f"{'Target':>8}  {'R:R':>5}  {'P&L':>10}  {'Beats?':>6}  {'Trades':>7}  {'Win%':>6}  {'Avg Win':>9}  {'Avg Loss':>9}  {'MaxDD':>10}"
    print(hdr)
    print("-" * 90)
    for t, r in results:
        rr_ratio = f"{t / ATR_STOP:.2f}"
        print(
            f"{t:>7}x  "
            f"{rr_ratio:>5}  "
            f"${r['pnl']:>9,.0f}  "
            f"{'YES' if r['beats'] else 'NO':>6}  "
            f"{r['trades']:>7}  "
            f"{r['wr']:>5.1f}%  "
            f"${r['avg_w']:>8,.0f}  "
            f"${r['avg_l']:>8,.0f}  "
            f"${r['dd']:>9,.0f}"
        )
    print("=" * 90)
    best = max(results, key=lambda x: x[1]["pnl"])
    print(f"Best target: {best[0]}x  =>  ${best[1]['pnl']:,.0f} P&L")


if __name__ == "__main__":
    import run_filter_comparison as rfc

    for label, csv in DATASETS:
        print(f"\nLoading {csv} ...")
        rfc.DATA_FILE = csv
        base_df = load_data()
        print(f"  {len(base_df):,} bars loaded")

        results = []
        for t in ATR_TARGETS:
            print(f"  target={t}x  stop={ATR_STOP}x ...")
            r = run(base_df, t)
            results.append((t, r))

        print_results(label, results, results[0][1]["bh"])
