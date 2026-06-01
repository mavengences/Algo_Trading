"""
Winningest strategies WITH STOP LOSS across 30d / 3mo / 6mo / 1yr.
All on dense continuous front-month data. Stop fixed 2.0x, target 3.0x.
"""

import pandas as pd
import warnings

from backtest_es_signals import generate_signals, backtest_strategy
import run_filter_comparison as rfc
from strategy_comparison import (
    add_extra_indicators, signals_adx_baseline, signals_dual_mode,
    signals_trend_aligned, compute_trend_overlay,
)

warnings.filterwarnings("ignore")

import sys
ATR_STOP   = 9999.0 if "--nostop" in sys.argv else 2.0   # 9999 = stop never triggers
ATR_TARGET = 3.0

TIMEFRAMES = [
    ("30-Day",  "ES_continuous_5min_30d.csv"),
    ("3-Month", "ES_continuous_5min_3mo.csv"),
    ("6-Month", "ES_continuous_5min_6mo.csv"),
    ("1-Year",  "ES_continuous_5min_1yr.csv"),
]

# strategy name -> signal function (None = special handling for overlay)
STRATS = [
    ("Baseline (no filter)", lambda df: generate_signals(df)),
    ("ADX Regime Gate",      signals_adx_baseline),
    ("S1 Dual-mode",         signals_dual_mode),
    ("S2 Trend-aligned MR",  signals_trend_aligned),
    ("S3 MR + Overlay",      "OVERLAY"),
]


def run_one(df, sig):
    if sig == "OVERLAY":
        d   = signals_adx_baseline(df.copy())
        out = backtest_strategy(d, atr_stop=ATR_STOP, atr_target=ATR_TARGET)
        overlay, _ = compute_trend_overlay(df)
        pnl = out["net_portfolio"].iloc[-1] - 100_000 + overlay.iloc[-1]
    else:
        d   = sig(df.copy())
        out = backtest_strategy(d, atr_stop=ATR_STOP, atr_target=ATR_TARGET)
        pnl = out["net_portfolio"].iloc[-1] - 100_000
    bh    = out["buy_hold_capital"].iloc[-1] - 100_000
    exits = out[out["trade_action"].str.contains("EXIT", na=False)]
    n     = len(exits)
    wins  = (exits["trade_pnl"] > 0).sum()
    wr    = wins / n * 100 if n > 0 else 0.0
    dd    = (out["net_portfolio"] - out["net_portfolio"].cummax()).min()
    return dict(pnl=pnl, bh=bh, trades=n, wr=wr, dd=dd, beats=pnl > bh)


if __name__ == "__main__":
    all_results = {}
    bh_by_tf    = {}
    for tf_name, csv in TIMEFRAMES:
        print(f"Loading {tf_name} ({csv}) ...")
        rfc.DATA_FILE = csv
        df = rfc.load_data()
        df = add_extra_indicators(df)
        res = {}
        for sname, sig in STRATS:
            res[sname] = run_one(df, sig)
        all_results[tf_name] = res
        bh_by_tf[tf_name] = res["Baseline (no filter)"]["bh"]
        print(f"  done ({len(df):,} bars)\n")

    # ---- table: strategies as rows, timeframes as columns ----
    stop_label = "NO STOP LOSS (target/signal exits only" if ATR_STOP > 100 else "WITH STOP LOSS (2.0x stop"
    print("=" * 110)
    print(f"STRATEGY P&L {stop_label}, 3.0x target) -- dense continuous front-month data")
    print("=" * 110)
    col_w = 18
    header = f"  {'Strategy':<22}" + "".join(f"{tf:>{col_w}}" for tf, _ in TIMEFRAMES)
    print(header)
    print(f"  {'B&H benchmark':<22}" + "".join(f"{'$'+format(bh_by_tf[tf],',.0f'):>{col_w}}" for tf, _ in TIMEFRAMES))
    print("  " + "-" * 106)
    for sname, _ in STRATS:
        row = f"  {sname:<22}"
        for tf, _ in TIMEFRAMES:
            r = all_results[tf][sname]
            mark = "*" if r["beats"] else " "
            row += f"{('$'+format(r['pnl'],',.0f'))+mark:>{col_w}}"
        print(row)
    print("  " + "-" * 106)
    print("  (* = beats Buy & Hold for that timeframe)")
    print("=" * 110)
    print()

    # ---- winner per timeframe ----
    print("WINNINGEST STRATEGY PER TIMEFRAME (with stop loss):")
    for tf, _ in TIMEFRAMES:
        res = all_results[tf]
        best = max(res.items(), key=lambda kv: kv[1]["pnl"])
        name, r = best
        verdict = "BEATS B&H" if r["beats"] else f"loses to B&H by ${r['bh']-r['pnl']:,.0f}"
        print(f"  {tf:<9}: {name:<22} ${r['pnl']:>9,.0f}  (B&H ${r['bh']:,.0f}) -- {verdict}"
              f"  | {r['trades']} trades, {r['wr']:.1f}% win, DD ${r['dd']:,.0f}")
