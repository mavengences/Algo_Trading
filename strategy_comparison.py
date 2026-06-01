"""
strategy_comparison.py
Three regime-aware strategies vs ADX baseline on 1-year ES data.
ATR stop=2.0x, target=3.0x throughout (optimal from grid search).

Strategy 1 — Dual-mode regime switching
  ADX < 25  -> mean-reversion entries (BB + RSI + VWAP)
  ADX >= 25 -> breakout in trend direction (20-bar high/low, DI-confirmed)

Strategy 2 — Trend-aligned mean-reversion
  Only longs when close > EMA(200); only shorts when close < EMA(200)
  Eliminates counter-trend mean-reversion that fights the trend

Strategy 3 — Mean-reversion + trend overlay
  ADX-gated mean-reversion (1 contract, same as baseline)
  + independent 0.5-contract long position when close > EMA(200)
  Captures trend gains without changing the core strategy logic
"""

import pandas as pd
import numpy as np
import warnings
from datetime import time as dtime

from backtest_es_signals import add_indicators, generate_signals, backtest_strategy, calculate_atr
import run_filter_comparison as rfc

warnings.filterwarnings("ignore")

DATA_FILE  = "ES_continuous_5min_6mo.csv"
ATR_STOP   = 2.0
ATR_TARGET = 3.0
POINT_VALUE = 50
COMMISSION  = 2.50  # per side per contract


# ---------------------------------------------------------------------------
# Extra indicators needed by these strategies
# ---------------------------------------------------------------------------

def add_extra_indicators(df):
    """Adds plus_di, minus_di, ema200 to the pre-loaded dataframe."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    period = 50
    alpha = 1 / period

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    up   = high - high.shift(1)
    down = low.shift(1) - low

    plus_dm  = pd.Series(np.where((up > down)   & (up   > 0), up,   0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up)   & (down > 0), down, 0.0), index=df.index)

    tr_s     = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    df["plus_di"]  = 100 * plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / tr_s
    df["minus_di"] = 100 * minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / tr_s

    df["ema200"] = close.ewm(span=200, adjust=False).mean()
    return df


# ---------------------------------------------------------------------------
# ADX baseline (Filter 3 as established — ranging only, 3.0x target)
# ---------------------------------------------------------------------------

def signals_adx_baseline(df):
    df = generate_signals(df)
    ranging = df["adx50"] < 25
    df.loc[~ranging, "buy_signal"]  = 0
    df.loc[~ranging, "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Strategy 1: Dual-mode
# Ranging (ADX < 25): mean-reversion entries as normal
# Trending (ADX >= 25): breakout in the direction of the dominant DI
# ---------------------------------------------------------------------------

def signals_dual_mode(df):
    df = generate_signals(df)
    ranging   = df["adx50"] < 25
    trending  = ~ranging

    # 20-bar high/low breakout for trend entries (shift(1) avoids look-ahead)
    high20 = df["high"].rolling(20).max().shift(1)
    low20  = df["low"].rolling(20).min().shift(1)

    trend_up   = trending & (df["plus_di"] > df["minus_di"])
    trend_down = trending & (df["minus_di"] > df["plus_di"])

    mo_buy  = (trend_up   & (df["close"] > high20)).astype(int)
    mo_sell = (trend_down & (df["close"] < low20)).astype(int)

    # In ranging: keep original mean-reversion signals
    # In trending: use breakout signals
    df["buy_signal"]  = (ranging & df["buy_signal"].astype(bool)).astype(int)  | mo_buy
    df["sell_signal"] = (ranging & df["sell_signal"].astype(bool)).astype(int) | mo_sell
    return df


# ---------------------------------------------------------------------------
# Strategy 2: Trend-aligned mean-reversion
# Only take longs when close > EMA(200); only shorts when close < EMA(200)
# Also applies ADX gate so we stay in the mean-reversion regime
# ---------------------------------------------------------------------------

def signals_trend_aligned(df):
    df = generate_signals(df)
    ranging = df["adx50"] < 25
    bull    = df["close"] > df["ema200"]
    bear    = df["close"] < df["ema200"]

    df.loc[~ranging,        "buy_signal"]  = 0
    df.loc[~ranging,        "sell_signal"] = 0
    df.loc[~bull,           "buy_signal"]  = 0
    df.loc[~bear,           "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Strategy 3: Mean-reversion + trend overlay
# Run the ADX baseline mean-reversion as normal, then add a 0.5-contract
# long position that is held whenever close > EMA(200).
# ---------------------------------------------------------------------------

def compute_trend_overlay(df):
    """Returns cumulative equity series for the 0.5-contract EMA200 overlay."""
    ema       = df["ema200"]
    in_trend  = df["close"] > ema

    HALF = 0.5
    realized  = 0.0
    entry_px  = None
    equity    = []
    trades    = 0

    for i in range(len(df)):
        px   = df["close"].iloc[i]
        prev = in_trend.iloc[i - 1] if i > 0 else False
        curr = in_trend.iloc[i]

        if curr and not prev:          # enter trend
            entry_px  = px
            realized -= COMMISSION * HALF
            trades   += 1

        if not curr and prev and entry_px is not None:  # exit trend
            realized += (px - entry_px) * POINT_VALUE * HALF - COMMISSION * HALF
            entry_px  = None

        unr = (px - entry_px) * POINT_VALUE * HALF if entry_px is not None else 0.0
        equity.append(realized + unr)

    return pd.Series(equity, index=df.index), trades


def run_strategy3(df):
    """Baseline mean-reversion P&L + trend overlay P&L."""
    mr_df   = signals_adx_baseline(df.copy())
    mr_out  = backtest_strategy(mr_df, atr_stop=ATR_STOP, atr_target=ATR_TARGET)
    mr_pnl  = mr_out["net_portfolio"].iloc[-1] - 100_000

    overlay, overlay_trades = compute_trend_overlay(df)
    overlay_pnl = overlay.iloc[-1]

    combined_pnl = mr_pnl + overlay_pnl
    bh = mr_out["buy_hold_capital"].iloc[-1] - 100_000

    exits = mr_out[mr_out["trade_action"].str.contains("EXIT", na=False)]
    n     = len(exits)
    wins  = (exits["trade_pnl"] > 0).sum()
    wr    = wins / n * 100 if n > 0 else 0.0
    dd_mr = (mr_out["net_portfolio"] - mr_out["net_portfolio"].cummax()).min()

    return dict(
        pnl=combined_pnl, bh=bh, mr_pnl=mr_pnl, overlay_pnl=overlay_pnl,
        overlay_trades=overlay_trades, trades=n, wr=wr, dd=dd_mr,
        beats=combined_pnl > bh
    )


# ---------------------------------------------------------------------------
# Generic runner for strategies 1 and 2
# ---------------------------------------------------------------------------

def run_strategy(df, signal_fn):
    d       = signal_fn(df.copy())
    out     = backtest_strategy(d, atr_stop=ATR_STOP, atr_target=ATR_TARGET)
    pnl     = out["net_portfolio"].iloc[-1] - 100_000
    bh      = out["buy_hold_capital"].iloc[-1] - 100_000
    exits   = out[out["trade_action"].str.contains("EXIT", na=False)]
    n       = len(exits)
    wins    = (exits["trade_pnl"] > 0).sum()
    wr      = wins / n * 100 if n > 0 else 0.0
    dd      = (out["net_portfolio"] - out["net_portfolio"].cummax()).min()
    signals = int(d["buy_signal"].sum() + d["sell_signal"].sum())
    return dict(pnl=pnl, bh=bh, trades=n, wr=wr, dd=dd, signals=signals,
                beats=pnl > bh, out=out)


# ---------------------------------------------------------------------------
# Trade audit — verifies signals, entries, and P&L math
# ---------------------------------------------------------------------------

def audit_trades(df_out, label, n=12):
    print(f"\n{'='*95}")
    print(f"TRADE AUDIT: {label}  (first {n} completed trades)")
    print(f"{'='*95}")

    # Signal counts
    buys  = int(df_out["buy_signal"].sum())
    sells = int(df_out["sell_signal"].sum())
    print(f"  Total buy signals: {buys}   Total sell signals: {sells}")

    entries = df_out[df_out["trade_action"].str.contains("BUY_LONG|SELL_SHORT", na=False)]
    exits   = df_out[df_out["trade_action"].str.contains("EXIT", na=False)]
    print(f"  Total entries: {len(entries)}   Total exits: {len(exits)}")

    if len(exits) == 0:
        print("  No completed trades found.")
        return

    print()
    hdr = f"  {'#':>3}  {'Entry Date':<22}  {'Side':<5}  {'Entry':>8}  {'Exit Date':<22}  {'Exit':>8}  {'Exit Type':<25}  {'P&L':>8}  {'Math OK'}"
    print(hdr)
    print("  " + "-" * 115)

    entry_queue = []
    for _, row in df_out.iterrows():
        action = row["trade_action"]
        if pd.isna(action) or action == "":
            continue
        if "BUY_LONG" in action or "SELL_SHORT" in action:
            side = "LONG" if "BUY_LONG" in action or "EXIT_SHORT" in action else "SHORT"
            if "BUY_LONG" in action:
                side = "LONG"
            elif "SELL_SHORT" in action:
                side = "SHORT"
            entry_queue.append((row["date"], row["close"], side))
        if "EXIT" in action and entry_queue:
            entry_date, entry_px, side = entry_queue.pop(0)
            exit_px   = row["close"]
            stored_pnl = row["trade_pnl"]
            if side == "LONG":
                expected_pnl = (exit_px - entry_px) * POINT_VALUE - COMMISSION
            else:
                expected_pnl = (entry_px - exit_px) * POINT_VALUE - COMMISSION
            ok = abs(expected_pnl - stored_pnl) < 0.01

            exit_type = action[:25]
            idx = len([x for x in [] if x])  # counter
            print(
                f"  {len(entry_queue)+1:>3}  "
                f"{str(entry_date):<22}  "
                f"{side:<5}  "
                f"{entry_px:>8.2f}  "
                f"{str(row['date']):<22}  "
                f"{exit_px:>8.2f}  "
                f"{exit_type:<25}  "
                f"${stored_pnl:>7.0f}  "
                f"{'OK' if ok else 'MISMATCH'}"
            )
            if len(entry_queue) == 0 and _ > 0:
                count = len(df_out.loc[:df_out.index.get_loc(df_out[df_out["trade_action"] == action].index[0]), :])

        if sum(1 for _ in [1] if True) >= n:
            break

    # Simpler clean audit
    print()
    print("  --- Clean verification (computed independently) ---")
    trade_rows = []
    last_entry = {}

    for _, row in df_out.iterrows():
        action = row.get("trade_action", "")
        if pd.isna(action):
            action = ""
        if "BUY_LONG" in action and "EXIT" not in action:
            last_entry = {"date": row["date"], "price": row["close"], "side": "LONG"}
        elif "SELL_SHORT" in action and "EXIT" not in action:
            last_entry = {"date": row["date"], "price": row["close"], "side": "SHORT"}
        elif "EXIT" in action and last_entry:
            entry_px  = last_entry["price"]
            exit_px   = row["close"]
            side      = last_entry["side"]
            stored    = row["trade_pnl"]
            if side == "LONG":
                calc = (exit_px - entry_px) * POINT_VALUE - COMMISSION
            else:
                calc = (entry_px - exit_px) * POINT_VALUE - COMMISSION
            trade_rows.append({
                "entry_date": last_entry["date"],
                "side":       side,
                "entry_px":   entry_px,
                "exit_date":  row["date"],
                "exit_px":    exit_px,
                "exit_type":  action[:30],
                "stored_pnl": stored,
                "calc_pnl":   calc,
                "ok":         abs(calc - stored) < 0.02,
            })
            last_entry = {}
            if len(trade_rows) >= n:
                break

    if not trade_rows:
        print("  No completed trades to verify.")
        return

    print(f"  {'#':>3}  {'Side':<5}  {'Entry':>8}  {'Exit':>8}  {'Exit Type':<30}  {'Stored P&L':>11}  {'Calc P&L':>10}  Match")
    print("  " + "-" * 100)
    for i, t in enumerate(trade_rows, 1):
        print(
            f"  {i:>3}  "
            f"{t['side']:<5}  "
            f"{t['entry_px']:>8.2f}  "
            f"{t['exit_px']:>8.2f}  "
            f"{t['exit_type']:<30}  "
            f"${t['stored_pnl']:>10.2f}  "
            f"${t['calc_pnl']:>9.2f}  "
            f"{'OK' if t['ok'] else 'MISMATCH'}"
        )

    mismatches = sum(1 for t in trade_rows if not t["ok"])
    print(f"\n  Verified {len(trade_rows)} trades. Mismatches: {mismatches}")
    print(f"{'='*95}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Loading {DATA_FILE} ...")
    rfc.DATA_FILE = DATA_FILE
    base_df = rfc.load_data()
    base_df = add_extra_indicators(base_df)
    print(f"  {len(base_df):,} bars  ({base_df['date'].iloc[0]} to {base_df['date'].iloc[-1]})")
    print()

    print("Running ADX Baseline ...")
    baseline = run_strategy(base_df, signals_adx_baseline)

    print("Running Strategy 1: Dual-mode ...")
    s1 = run_strategy(base_df, signals_dual_mode)

    print("Running Strategy 2: Trend-aligned mean-reversion ...")
    s2 = run_strategy(base_df, signals_trend_aligned)

    print("Running Strategy 3: Mean-reversion + trend overlay ...")
    s3 = run_strategy3(base_df)

    bh = baseline["bh"]

    print()
    print("=" * 105)
    print(f"STRATEGY COMPARISON — 1-YEAR ES  (ATR stop={ATR_STOP}x  target={ATR_TARGET}x)")
    print(f"B&H benchmark: ${bh:,.0f}")
    print("=" * 105)
    hdr = f"  {'Strategy':<38}  {'P&L':>10}  {'vs B&H':>9}  {'Beats?':>6}  {'Trades':>7}  {'Win%':>6}  {'MaxDD':>10}"
    print(hdr)
    print("  " + "-" * 95)

    rows = [
        ("ADX Baseline (mean-reversion only)", baseline),
        ("Strategy 1: Dual-mode",              s1),
        ("Strategy 2: Trend-aligned MR",       s2),
        ("Strategy 3: MR + Trend Overlay",     s3),
    ]

    for label, r in rows:
        delta = r["pnl"] - bh
        print(
            f"  {label:<38}  "
            f"${r['pnl']:>9,.0f}  "
            f"${delta:>+8,.0f}  "
            f"{'YES' if r['beats'] else 'NO':>6}  "
            f"{r['trades']:>7}  "
            f"{r['wr']:>5.1f}%  "
            f"${r['dd']:>9,.0f}"
        )
        if label == "Strategy 3: MR + Trend Overlay":
            detail = f"(MR leg: ${s3['mr_pnl']:,.0f},  overlay leg: ${s3['overlay_pnl']:,.0f},  overlay trades: {s3['overlay_trades']})"
            print(f"    {detail}")

    print("=" * 105)

    best = max(rows[1:], key=lambda x: x[1]["pnl"])
    print(f"\nWinner: {best[0]}  =>  ${best[1]['pnl']:,.0f}  ({'BEATS' if best[1]['beats'] else 'vs'} B&H ${bh:,.0f})")
    print()

    # Trade audit on ADX baseline and the winning strategy
    audit_trades(baseline["out"], "ADX Baseline")
    if best[0] != "ADX Baseline (mean-reversion only)" and best[0] != "Strategy 3: MR + Trend Overlay":
        audit_trades(best[1]["out"], best[0])
