"""
Export full backtest spreadsheets (CSV) for the configurations that BEAT B&H.
Both are ADX-gated mean-reversion on 6-month data:
  1) ADX Baseline, ATR target 1.5x  (+$26,852 vs B&H +$26,825)
  2) ADX Baseline, ATR target 3.0x  (+$30,740 vs B&H +$26,825)

Each CSV contains every bar with: OHLCV, indicators (bb/rsi/vwap/atr/adx50),
buy_signal, sell_signal, position, trade_action, trade_pnl, and running equity.
Plus a separate trades-only CSV listing each completed round-trip trade.
"""

import pandas as pd
import numpy as np
import warnings

from backtest_es_signals import generate_signals, backtest_strategy
import run_filter_comparison as rfc

warnings.filterwarnings("ignore")

DATA_FILE = "ES_202609_5min_6mo.csv"
ATR_STOP  = 2.0

CONFIGS = [
    ("ADX_1.5x", 1.5),
    ("ADX_3.0x", 3.0),
]


def signals_adx(df):
    df = generate_signals(df)
    ranging = df["adx50"] < 25
    df.loc[~ranging, "buy_signal"]  = 0
    df.loc[~ranging, "sell_signal"] = 0
    return df


def build_trades_table(out):
    """Extract each completed round-trip trade into one row."""
    rows = []
    last = None
    for _, r in out.iterrows():
        a = r["trade_action"]
        if pd.isna(a) or a == "":
            continue
        if "BUY_LONG" in a and "EXIT" not in a:
            last = {"entry_date": r["date"], "entry_px": r["close"], "side": "LONG"}
        elif "SELL_SHORT" in a and "EXIT" not in a:
            last = {"entry_date": r["date"], "entry_px": r["close"], "side": "SHORT"}
        elif "EXIT" in a and last:
            entry_px = last["entry_px"]
            exit_px  = r["close"]
            side     = last["side"]
            calc = ((exit_px - entry_px) if side == "LONG" else (entry_px - exit_px)) * 50 - 2.50
            rows.append({
                "entry_date": last["entry_date"],
                "exit_date":  r["date"],
                "side":       side,
                "entry_price": entry_px,
                "exit_price":  exit_px,
                "exit_type":   a,
                "trade_pnl":   r["trade_pnl"],
                "verify_pnl":  round(calc, 2),
                "math_ok":     abs(calc - r["trade_pnl"]) < 0.02,
            })
            # handle flip entries (EXIT_..._AND_BUY/SELL opens a new position same bar)
            if "AND_BUY_LONG" in a:
                last = {"entry_date": r["date"], "entry_px": r["close"], "side": "LONG"}
            elif "AND_SELL_SHORT" in a:
                last = {"entry_date": r["date"], "entry_px": r["close"], "side": "SHORT"}
            else:
                last = None
    return pd.DataFrame(rows)


OUTPUT_COLS = [
    "date", "open", "high", "low", "close", "volume",
    "atr", "adx50", "bb_mid", "bb_upper", "bb_lower",
    "rsi", "vwap",
    "buy_signal", "sell_signal",
    "position", "trade_action", "trade_pnl",
    "unrealized_pnl", "realized_pnl", "net_portfolio",
    "buy_hold_capital", "buy_hold_pnl",
]


if __name__ == "__main__":
    print(f"Loading {DATA_FILE} ...")
    rfc.DATA_FILE = DATA_FILE
    base_df = rfc.load_data()
    print(f"  {len(base_df):,} bars\n")

    for name, target in CONFIGS:
        d   = signals_adx(base_df.copy())
        out = backtest_strategy(d, atr_stop=ATR_STOP, atr_target=target)

        pnl = out["net_portfolio"].iloc[-1] - 100_000
        bh  = out["buy_hold_capital"].iloc[-1] - 100_000

        cols = [c for c in OUTPUT_COLS if c in out.columns]
        full_path = f"WINNING_{name}_6mo_full.csv"
        out[cols].to_csv(full_path, index=False)

        trades = build_trades_table(out)
        trades_path = f"WINNING_{name}_6mo_trades.csv"
        trades.to_csv(trades_path, index=False)

        n_buy   = int(out["buy_signal"].sum())
        n_sell  = int(out["sell_signal"].sum())
        n_trade = len(trades)
        n_ok    = int(trades["math_ok"].sum()) if n_trade else 0
        wins    = int((trades["trade_pnl"] > 0).sum()) if n_trade else 0
        wr      = wins / n_trade * 100 if n_trade else 0

        print(f"=== {name}  (target {target}x) ===")
        print(f"  Strategy P&L:  ${pnl:,.0f}   B&H: ${bh:,.0f}   BEATS: {'YES' if pnl > bh else 'NO'}")
        print(f"  Buy signals: {n_buy}   Sell signals: {n_sell}")
        print(f"  Completed trades: {n_trade}   Win rate: {wr:.1f}%   Math verified OK: {n_ok}/{n_trade}")
        print(f"  Full bar-by-bar CSV: {full_path}  ({len(out):,} rows)")
        print(f"  Trades-only CSV:     {trades_path}  ({n_trade} rows)")
        print()

    print("Done. Open the WINNING_*.csv files in Excel to inspect signals and trades.")
