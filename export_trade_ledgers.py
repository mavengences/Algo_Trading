"""
Export full trade-by-trade ledgers to .xlsx for two strategies.
Picked: ADX Regime Gate  and  S1 Dual-mode (6-month continuous data, with stop).
Each row = one completed trade, including the indicator values at entry that
triggered it, plus an independent P&L re-check column.
"""

import pandas as pd
import warnings

from backtest_es_signals import generate_signals, backtest_strategy
import run_filter_comparison as rfc
from strategy_comparison import add_extra_indicators, signals_adx_baseline, signals_dual_mode

warnings.filterwarnings("ignore")

DATA_FILE  = "ES_continuous_5min_6mo.csv"
ATR_STOP   = 2.0
ATR_TARGET = 3.0
POINT      = 50
COMM       = 2.50

PICKS = [
    ("ADX_Regime_Gate", signals_adx_baseline),
    ("S1_Dual_mode",    signals_dual_mode),
]


def build_ledger(out):
    rows, last, running = [], None, 0.0
    for _, r in out.iterrows():
        a = r["trade_action"]
        if pd.isna(a) or a == "":
            continue
        opened_long  = ("BUY_LONG"   in a) and ("EXIT" not in a)
        opened_short = ("SELL_SHORT" in a) and ("EXIT" not in a)
        if opened_long or opened_short:
            last = {"date": r["date"], "px": r["close"], "side": "LONG" if opened_long else "SHORT",
                    "rsi": r["rsi"], "bb_l": r["bb_lower"], "bb_u": r["bb_upper"],
                    "vwap": r["vwap"], "atr": r["atr"]}
        if "EXIT" in a and last:
            entry, exitpx, side = last["px"], r["close"], last["side"]
            pts  = (exitpx - entry) if side == "LONG" else (entry - exitpx)
            calc = pts * POINT - COMM
            running += r["trade_pnl"]
            rows.append({
                "entry_time": last["date"], "side": side, "entry_price": entry,
                "rsi_at_entry": round(last["rsi"], 1),
                "bb_lower": round(last["bb_l"], 2), "bb_upper": round(last["bb_u"], 2),
                "vwap_at_entry": round(last["vwap"], 2), "atr_at_entry": round(last["atr"], 2),
                "exit_time": r["date"], "exit_price": exitpx,
                "exit_reason": a, "points": round(pts, 2),
                "pnl_$": r["trade_pnl"], "recheck_$": round(calc, 2),
                "match": "OK" if abs(calc - r["trade_pnl"]) < 0.02 else "MISMATCH",
                "cumulative_$": round(running, 2),
            })
            # handle same-bar flip
            if "AND_BUY_LONG" in a:
                last = {"date": r["date"], "px": r["close"], "side": "LONG",
                        "rsi": r["rsi"], "bb_l": r["bb_lower"], "bb_u": r["bb_upper"],
                        "vwap": r["vwap"], "atr": r["atr"]}
            elif "AND_SELL_SHORT" in a:
                last = {"date": r["date"], "px": r["close"], "side": "SHORT",
                        "rsi": r["rsi"], "bb_l": r["bb_lower"], "bb_u": r["bb_upper"],
                        "vwap": r["vwap"], "atr": r["atr"]}
            else:
                last = None
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rfc.DATA_FILE = DATA_FILE
    df = add_extra_indicators(rfc.load_data())
    print(f"Loaded {len(df):,} bars\n")

    for name, sig in PICKS:
        d   = sig(df.copy())
        out = backtest_strategy(d, atr_stop=ATR_STOP, atr_target=ATR_TARGET)
        led = build_ledger(out)

        total  = led["pnl_$"].sum()
        wins   = (led["pnl_$"] > 0).sum()
        wr     = wins / len(led) * 100
        mism   = (led["match"] != "OK").sum()

        fname = f"TRADES_{name}_6mo.xlsx"
        with pd.ExcelWriter(fname, engine="openpyxl") as xl:
            led.to_excel(xl, sheet_name="trades", index=False)
            summary = pd.DataFrame({
                "metric": ["strategy", "data", "total trades", "winners", "win rate %",
                           "total P&L $", "P&L rechecks failed", "stop", "target"],
                "value":  [name, DATA_FILE, len(led), wins, round(wr, 1),
                           round(total, 2), mism, f"{ATR_STOP}x ATR", f"{ATR_TARGET}x ATR"],
            })
            summary.to_excel(xl, sheet_name="summary", index=False)

        print(f"{name}: {len(led)} trades, {wr:.1f}% win, P&L ${total:,.0f}, "
              f"rechecks failed: {mism}  ->  {fname}")
