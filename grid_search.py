import pandas as pd
from backtest_es_signals import add_indicators, generate_signals, backtest_strategy

df = pd.read_csv("ES_futures_1min_20260527_223451.csv")
for col in ["open", "high", "low", "close", "volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])

bh = (df["close"].iloc[-1] - df["close"].iloc[0]) * 50
print(f"Buy/Hold P&L: ${bh:,.2f}")
print()
print(f"{'Config':<35} {'P&L':>10} {'Trades':>7} {'WinRate':>8} {'MaxDD':>10}")
print("-" * 75)

for fast, slow in [(50, 200), (100, 300), (200, 500)]:
    for trail, hard in [(2.5, 4.0), (3.5, 6.0), (5.0, 8.0)]:
        d = add_indicators(df.copy(), ema_fast=fast, ema_slow=slow)
        d = generate_signals(d)
        d = backtest_strategy(d, atr_trailing=trail, atr_hard_stop=hard)
        pnl = d["net_portfolio"].iloc[-1] - 100000
        exits = d[d["trade_action"].str.contains("EXIT", na=False)]
        trades = len(exits)
        wins = (exits["trade_pnl"] > 0).sum()
        wr = wins / trades * 100 if trades > 0 else 0
        dd = (d["net_portfolio"] - d["net_portfolio"].cummax()).min()
        label = f"EMA {fast}/{slow} trail={trail} hard={hard}"
        print(f"{label:<35} ${pnl:>9,.0f} {trades:>7} {wr:>7.1f}% ${dd:>9,.0f}")
