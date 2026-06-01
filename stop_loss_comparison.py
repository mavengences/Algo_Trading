"""
Stop loss comparison: with vs without, on ADX baseline and Strategy 3.
'No stop' = atr_stop set to 9999 so it never triggers; exits only on target or opposite signal.
"""

import pandas as pd
import numpy as np
import warnings

from backtest_es_signals import generate_signals, backtest_strategy
import run_filter_comparison as rfc
from strategy_comparison import add_extra_indicators, signals_adx_baseline, compute_trend_overlay

warnings.filterwarnings("ignore")

DATA_FILE  = "ES_continuous_5min_1yr.csv"
ATR_TARGET = 3.0
NO_STOP    = 9999.0  # effectively no stop


def run_mr(df, atr_stop):
    d   = signals_adx_baseline(df.copy())
    out = backtest_strategy(d, atr_stop=atr_stop, atr_target=ATR_TARGET)
    return out


def summarize(out, label, overlay_pnl=0):
    pnl    = out["net_portfolio"].iloc[-1] - 100_000 + overlay_pnl
    bh     = out["buy_hold_capital"].iloc[-1] - 100_000
    exits  = out[out["trade_action"].str.contains("EXIT", na=False)]
    n      = len(exits)
    wins   = (exits["trade_pnl"] > 0).sum()
    wr     = wins / n * 100 if n > 0 else 0.0
    dd     = (out["net_portfolio"] - out["net_portfolio"].cummax()).min()
    avg_w  = exits.loc[exits["trade_pnl"] > 0, "trade_pnl"].mean() if wins > 0 else 0
    avg_l  = exits.loc[exits["trade_pnl"] < 0, "trade_pnl"].mean() if (n - wins) > 0 else 0
    stops  = exits["trade_action"].str.contains("STOP").sum()
    tgts   = exits["trade_action"].str.contains("TARGET").sum()
    sigs   = exits["trade_action"].str.contains("EXIT_LONG$|EXIT_SHORT$", regex=True).sum()
    return dict(label=label, pnl=pnl, bh=bh, trades=n, wr=wr, dd=dd,
                avg_w=avg_w, avg_l=avg_l, stops=stops, tgts=tgts, sigs=sigs,
                beats=pnl > bh)


if __name__ == "__main__":
    print(f"Loading {DATA_FILE} ...")
    rfc.DATA_FILE = DATA_FILE
    df = rfc.load_data()
    df = add_extra_indicators(df)
    print(f"  {len(df):,} bars loaded\n")

    overlay_eq, _ = compute_trend_overlay(df)
    overlay_pnl   = overlay_eq.iloc[-1]

    runs = [
        ("ADX Baseline   WITH stop (2.0x)",  run_mr(df, 2.0),       0),
        ("ADX Baseline   NO stop",            run_mr(df, NO_STOP),   0),
        ("Strategy 3     WITH stop (2.0x)",  run_mr(df, 2.0),        overlay_pnl),
        ("Strategy 3     NO stop",            run_mr(df, NO_STOP),   overlay_pnl),
    ]

    results = [summarize(out, label, ov) for label, out, ov in runs]
    bh = results[0]["bh"]

    print("=" * 115)
    print(f"STOP LOSS COMPARISON -- 1-YEAR ES  (target={ATR_TARGET}x fixed)")
    print(f"B&H benchmark: ${bh:,.0f}")
    print("=" * 115)
    hdr = (f"  {'Strategy':<40}  {'P&L':>10}  {'Beats?':>6}  {'Trades':>7}  "
           f"{'Win%':>6}  {'Avg Win':>8}  {'Avg Loss':>9}  {'MaxDD':>10}  "
           f"{'Stops':>6}  {'Targets':>8}  {'Sig-exit':>9}")
    print(hdr)
    print("  " + "-" * 107)
    for r in results:
        print(
            f"  {r['label']:<40}  "
            f"${r['pnl']:>9,.0f}  "
            f"{'YES' if r['beats'] else 'NO':>6}  "
            f"{r['trades']:>7}  "
            f"{r['wr']:>5.1f}%  "
            f"${r['avg_w']:>7,.0f}  "
            f"${r['avg_l']:>8,.0f}  "
            f"${r['dd']:>9,.0f}  "
            f"{r['stops']:>6}  "
            f"{r['tgts']:>8}  "
            f"{r['sigs']:>9}"
        )
    print("=" * 115)
    print()

    # Highlight the key tradeoff
    with_stop = results[0]
    no_stop   = results[1]
    print(f"Stop loss effect on ADX baseline:")
    print(f"  WITH stop:  ${with_stop['pnl']:,.0f}  |  {with_stop['stops']} stop exits  |  max DD ${with_stop['dd']:,.0f}")
    print(f"  NO stop:    ${no_stop['pnl']:,.0f}  |  0 stop exits  |  max DD ${no_stop['dd']:,.0f}")
    print()
    with_s3 = results[2]
    no_s3   = results[3]
    print(f"Stop loss effect on Strategy 3:")
    print(f"  WITH stop:  ${with_s3['pnl']:,.0f}  |  {with_s3['stops']} stop exits  |  max DD ${with_s3['dd']:,.0f}")
    print(f"  NO stop:    ${no_s3['pnl']:,.0f}  |  0 stop exits  |  max DD ${no_s3['dd']:,.0f}")
