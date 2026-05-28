import pandas as pd

df = pd.read_csv("ES_202609_5min_backtest_output.csv")

print("=== SHAPE ===")
print(f"Rows: {len(df)}, Cols: {len(df.columns)}")
print(f"Columns: {list(df.columns)}")

print()
print("=== SIGNAL COUNTS ===")
print(f"Buy signals:  {int(df['buy_signal'].sum())}")
print(f"Sell signals: {int(df['sell_signal'].sum())}")

print()
print("=== TRADE ACTION COUNTS ===")
actions = df[df["trade_action"].notna() & (df["trade_action"] != "")]["trade_action"].value_counts()
print(actions.to_string())

print()
print("=== FIRST 20 EXECUTED TRADES ===")
trades = df[df["trade_action"].notna() & (df["trade_action"] != "")][
    ["date", "close", "atr", "buy_signal", "sell_signal", "trade_action", "trade_pnl", "realized_pnl"]
].head(20)
print(trades.to_string())

print()
print("=== SANITY CHECK ===")
final_realized = df["realized_pnl"].iloc[-1]
final_unrealized = df["unrealized_pnl"].iloc[-1]
final_portfolio = df["net_portfolio"].iloc[-1]
open_pos = int(df["position"].iloc[-1])
print(f"Final realized P&L:    ${final_realized:,.2f}")
print(f"Unrealized P&L at end: ${final_unrealized:,.2f}  (open position: {open_pos})")
print(f"Total (r + u):         ${final_realized + final_unrealized:,.2f}")
print(f"Final net_portfolio:   ${final_portfolio:,.2f}")
print(f"Expected (100k + r+u): ${100000 + final_realized + final_unrealized:,.2f}")
match = abs((100000 + final_realized + final_unrealized) - final_portfolio) < 0.01
print(f"Accounting check:      {'PASS' if match else 'FAIL'}")
