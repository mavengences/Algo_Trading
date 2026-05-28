import pandas as pd
import numpy as np
import argparse
import os
import sys


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def add_indicators(df, bb_window=20, bb_std=2, rsi_period=14, atr_period=14):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Bollinger Bands
    df["bb_mid"] = df["close"].rolling(bb_window).mean()
    df["bb_std"] = df["close"].rolling(bb_window).std()
    df["bb_upper"] = df["bb_mid"] + bb_std * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - bb_std * df["bb_std"]
    df["bb_width"] = df["bb_upper"] - df["bb_lower"]

    # RSI
    df["rsi"] = calculate_rsi(df["close"], period=rsi_period)

    # VWAP — reset by calendar date
    df["session_date"] = df["date"].dt.date
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    df["tpv"] = typical_price * df["volume"]
    df["cum_tpv"] = df.groupby("session_date")["tpv"].cumsum()
    df["cum_volume"] = df.groupby("session_date")["volume"].cumsum()
    df["vwap"] = df["cum_tpv"] / df["cum_volume"]

    # ATR for dynamic stop/target sizing
    df["atr"] = calculate_atr(df, period=atr_period)

    return df


def generate_signals(df, rsi_buy=35, rsi_sell=65, use_vwap_filter=True):
    """
    Mean-reversion entries at price extremes.

    Buy:   close < BB lower  AND  RSI oversold  AND (optional) close < VWAP
    Short: close > BB upper  AND  RSI overbought AND (optional) close > VWAP

    Exits are managed in backtest_strategy() using ATR-based targets and stops.
    """
    df = df.copy()

    buy_cond = (df["close"] < df["bb_lower"]) & (df["rsi"] <= rsi_buy)
    sell_cond = (df["close"] > df["bb_upper"]) & (df["rsi"] >= rsi_sell)

    if use_vwap_filter:
        buy_cond = buy_cond & (df["close"] < df["vwap"])
        sell_cond = sell_cond & (df["close"] > df["vwap"])

    df["buy_signal"] = buy_cond.astype(int)
    df["sell_signal"] = sell_cond.astype(int)

    return df


def backtest_strategy(
    df,
    initial_capital=100000,
    contracts=1,
    point_value=50,
    commission_per_side=2.50,
    allow_short=True,
    atr_stop=2.0,
    atr_target=1.5,
):
    """
    ES futures: 1 point = $50 per contract.

    Mean-reversion exits using fixed ATR-based targets and stops:
      - Take profit when price moves atr_target * ATR in our favor
      - Cut loss when price moves atr_stop * ATR against us
      - Also exit immediately on opposite signal (trend reversal)

    This locks in mean-reversion gains quickly instead of riding through
    full cycles, keeping the win rate high and losses small.
    """
    df = df.copy()

    position = 0
    entry_price = None
    target_price = None
    stop_price = None

    cash = initial_capital
    realized_pnl = 0

    positions = []
    trade_actions = []
    trade_pnls = []
    unrealized_pnls = []
    realized_pnls = []
    equity_values = []

    for i, row in df.iterrows():
        close_price = row["close"]
        atr_val = row["atr"]

        action = ""
        trade_pnl = 0

        buy_signal = row["buy_signal"] == 1
        sell_signal = row["sell_signal"] == 1

        indicators_ready = not (
            pd.isna(row["bb_mid"]) or pd.isna(row["rsi"])
            or pd.isna(row["vwap"]) or pd.isna(atr_val)
        )

        if not indicators_ready:
            positions.append(position)
            trade_actions.append(action)
            trade_pnls.append(0)
            unrealized_pnls.append(0)
            realized_pnls.append(realized_pnl)
            equity_values.append(cash)
            continue

        def close_position(reason):
            nonlocal position, entry_price, target_price, stop_price, cash, realized_pnl
            if position == 1:
                pnl = (close_price - entry_price) * point_value * contracts - commission_per_side * contracts
            else:
                pnl = (entry_price - close_price) * point_value * contracts - commission_per_side * contracts
            realized_pnl += pnl
            cash += pnl
            position = 0
            entry_price = None
            target_price = None
            stop_price = None
            return pnl, reason

        def open_long():
            nonlocal position, entry_price, target_price, stop_price, cash, realized_pnl
            position = 1
            entry_price = close_price
            target_price = close_price + atr_target * atr_val
            stop_price = close_price - atr_stop * atr_val
            cash -= commission_per_side * contracts
            realized_pnl -= commission_per_side * contracts

        def open_short():
            nonlocal position, entry_price, target_price, stop_price, cash, realized_pnl
            position = -1
            entry_price = close_price
            target_price = close_price - atr_target * atr_val
            stop_price = close_price + atr_stop * atr_val
            cash -= commission_per_side * contracts
            realized_pnl -= commission_per_side * contracts

        # Manage open long
        if position == 1:
            hit_target = close_price >= target_price
            hit_stop = close_price <= stop_price

            if hit_stop:
                trade_pnl, action = close_position("EXIT_LONG_STOP")
                if allow_short and sell_signal:
                    open_short()
                    action = "EXIT_LONG_STOP_AND_SELL_SHORT"
            elif hit_target:
                trade_pnl, action = close_position("EXIT_LONG_TARGET")
                if allow_short and sell_signal:
                    open_short()
                    action = "EXIT_LONG_TARGET_AND_SELL_SHORT"
            elif sell_signal:
                trade_pnl, action = close_position("EXIT_LONG")
                if allow_short:
                    open_short()
                    action = "EXIT_LONG_AND_SELL_SHORT"

        # Manage open short
        elif position == -1:
            hit_target = close_price <= target_price
            hit_stop = close_price >= stop_price

            if hit_stop:
                trade_pnl, action = close_position("EXIT_SHORT_STOP")
                if buy_signal:
                    open_long()
                    action = "EXIT_SHORT_STOP_AND_BUY_LONG"
            elif hit_target:
                trade_pnl, action = close_position("EXIT_SHORT_TARGET")
                if buy_signal:
                    open_long()
                    action = "EXIT_SHORT_TARGET_AND_BUY_LONG"
            elif buy_signal:
                trade_pnl, action = close_position("EXIT_SHORT")
                open_long()
                action = "EXIT_SHORT_AND_BUY_LONG"

        # Flat — look for entry
        else:
            if buy_signal:
                open_long()
                action = "BUY_LONG"
            elif allow_short and sell_signal:
                open_short()
                action = "SELL_SHORT"

        # Mark-to-market
        if position == 1 and entry_price is not None:
            unrealized_pnl = (close_price - entry_price) * point_value * contracts
        elif position == -1 and entry_price is not None:
            unrealized_pnl = (entry_price - close_price) * point_value * contracts
        else:
            unrealized_pnl = 0

        equity = initial_capital + realized_pnl + unrealized_pnl

        positions.append(position)
        trade_actions.append(action)
        trade_pnls.append(trade_pnl)
        unrealized_pnls.append(unrealized_pnl)
        realized_pnls.append(realized_pnl)
        equity_values.append(equity)

    df["position"] = positions
    df["trade_action"] = trade_actions
    df["trade_pnl"] = trade_pnls
    df["unrealized_pnl"] = unrealized_pnls
    df["realized_pnl"] = realized_pnls
    df["net_portfolio"] = equity_values

    df["capital"] = initial_capital
    df["contracts"] = contracts
    df["point_value"] = point_value

    df["strategy_return"] = df["net_portfolio"].pct_change().fillna(0)
    df["buy_hold_pnl"] = (df["close"] - df["close"].iloc[0]) * point_value * contracts
    df["buy_hold_capital"] = initial_capital + df["buy_hold_pnl"]

    return df


def summarize_results(df):
    total_pnl = df["net_portfolio"].iloc[-1] - df["capital"].iloc[0]
    buy_hold_pnl = df["buy_hold_capital"].iloc[-1] - df["capital"].iloc[0]

    completed_trades = df[df["trade_action"].str.contains("EXIT", na=False)]
    num_completed_trades = len(completed_trades)

    winning_trades = completed_trades[completed_trades["trade_pnl"] > 0]
    losing_trades = completed_trades[completed_trades["trade_pnl"] < 0]

    win_rate = 0
    if num_completed_trades > 0:
        win_rate = len(winning_trades) / num_completed_trades * 100

    max_equity = df["net_portfolio"].cummax()
    drawdown = df["net_portfolio"] - max_equity
    max_drawdown = drawdown.min()

    print()
    print("=" * 60)
    print("BACKTEST SUMMARY")
    print("=" * 60)
    print(f"Final portfolio value: ${df['net_portfolio'].iloc[-1]:,.2f}")
    print(f"Strategy P&L:          ${total_pnl:,.2f}")
    print(f"Buy/Hold P&L:          ${buy_hold_pnl:,.2f}")
    print(f"Completed trades:      {num_completed_trades}")
    print(f"Winning trades:        {len(winning_trades)}")
    print(f"Losing trades:         {len(losing_trades)}")
    print(f"Win rate:              {win_rate:.2f}%")
    print(f"Max drawdown:          ${max_drawdown:,.2f}")
    print("=" * 60)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Mean-reversion backtest with ATR targets/stops for ES futures."
    )

    parser.add_argument("--input", default="ES_202609_5min_last_14_days.csv")
    parser.add_argument("--output", default="ES_202609_5min_backtest_output.csv")
    parser.add_argument("--initial-capital", type=float, default=100000)
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--bb-window", type=int, default=20)
    parser.add_argument("--bb-std", type=float, default=2.0)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--rsi-buy", type=float, default=35,
                        help="RSI threshold for buy signal. Default: 35")
    parser.add_argument("--rsi-sell", type=float, default=65,
                        help="RSI threshold for sell/short signal. Default: 65")
    parser.add_argument("--atr-period", type=int, default=14)
    parser.add_argument("--atr-stop", type=float, default=2.0,
                        help="ATR multiplier for stop loss. Default: 2.0")
    parser.add_argument("--atr-target", type=float, default=1.5,
                        help="ATR multiplier for profit target. Default: 1.5")
    parser.add_argument("--no-short", action="store_true")
    parser.add_argument("--no-vwap-filter", action="store_true")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.input)

    required_cols = ["date", "open", "high", "low", "close", "volume"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing columns: {missing_cols}", file=sys.stderr)
        sys.exit(1)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])

    df = add_indicators(df,
                        bb_window=args.bb_window,
                        bb_std=args.bb_std,
                        rsi_period=args.rsi_period,
                        atr_period=args.atr_period)

    df = generate_signals(df,
                          rsi_buy=args.rsi_buy,
                          rsi_sell=args.rsi_sell,
                          use_vwap_filter=not args.no_vwap_filter)

    df = backtest_strategy(df,
                           initial_capital=args.initial_capital,
                           contracts=args.contracts,
                           point_value=50,
                           commission_per_side=2.50,
                           allow_short=not args.no_short,
                           atr_stop=args.atr_stop,
                           atr_target=args.atr_target)

    output_cols = [
        "date", "open", "high", "low", "close", "volume",
        "atr", "bb_mid", "bb_upper", "bb_lower", "bb_width",
        "rsi", "vwap",
        "buy_signal", "sell_signal",
        "position", "trade_action", "trade_pnl",
        "unrealized_pnl", "realized_pnl", "net_portfolio",
        "capital", "buy_hold_capital", "buy_hold_pnl", "strategy_return",
    ]
    output_cols = [col for col in output_cols if col in df.columns]
    df[output_cols].to_csv(args.output, index=False)

    summarize_results(df)

    print(f"Saved output CSV: {os.path.abspath(args.output)}")
    print(f"Rows saved: {len(df)}")
    print()
    print(df[output_cols].tail())


if __name__ == "__main__":
    main()
