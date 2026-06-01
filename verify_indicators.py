"""
Independent verification of Bollinger Bands and RSI for both reports' data.
Recomputes each indicator from scratch (not reusing the production code path)
and compares against what add_indicators() actually produced.
"""

import pandas as pd
import numpy as np
from backtest_es_signals import add_indicators

FILES = [
    ("5-MINUTE  (Report 1 data)", "ES_continuous_5min_1yr.csv"),
    ("1-MINUTE  (Report 2 data)", "ES_30d_1min_frontmonth.csv"),
]


def wilder_rsi_manual(close, period=14):
    """Textbook Wilder RSI with SMA seed (what TradingView's ta.rsi uses)."""
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    n = len(close)
    avg_gain = np.full(n, np.nan)
    avg_loss = np.full(n, np.nan)
    if n > period:
        avg_gain[period] = np.nanmean(gain[1:period + 1])
        avg_loss[period] = np.nanmean(loss[1:period + 1])
        for i in range(period + 1, n):
            avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
            avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def verify(label, path):
    print("=" * 70)
    print(label, " —", path)
    print("=" * 70)
    raw = pd.read_csv(path)
    d = add_indicators(raw)
    close = d["close"]

    # ---------- BOLLINGER BANDS ----------
    sma = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=1)        # same convention as production
    up, lo = sma + 2 * std, sma - 2 * std
    e_mid = (d["bb_mid"]   - sma).abs().max()
    e_up  = (d["bb_upper"] - up ).abs().max()
    e_lo  = (d["bb_lower"] - lo ).abs().max()
    print("BOLLINGER BANDS (20 SMA +/- 2 std):")
    print(f"  max error vs independent recompute: mid {e_mid:.2e}, upper {e_up:.2e}, lower {e_lo:.2e}")
    print(f"  EXACT MATCH: {max(e_mid, e_up, e_lo) < 1e-9}")

    # ---------- RSI ----------
    # (a) recompute with the SAME method the code uses (Wilder via EWM) -> proves no coding bug
    delta = close.diff()
    g = delta.clip(lower=0); l = -delta.clip(upper=0)
    ag = g.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    al = l.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rsi_ewm = 100 - 100 / (1 + ag / al)
    e_rsi = (d["rsi"] - rsi_ewm).abs().max()

    # (b) textbook Wilder (SMA seed) -> convention cross-check vs TradingView
    rsi_txt = wilder_rsi_manual(close, 14)
    valid = (~np.isnan(rsi_txt)) & d["rsi"].notna()
    conv_diff = np.abs(d["rsi"].to_numpy()[valid] - rsi_txt[valid])
    # difference on the latter half (after convergence)
    half = valid.copy(); half[: len(half)//2] = False
    late_diff = np.abs(d["rsi"].to_numpy()[half] - rsi_txt[half])

    print("RSI (Wilder, 14):")
    print(f"  max error vs independent recompute (same EWM method): {e_rsi:.2e}")
    print(f"  EXACT MATCH: {e_rsi < 1e-9}")
    print(f"  bounds 0-100 respected: {d['rsi'].dropna().between(0,100).all()}")
    print(f"  vs textbook Wilder (SMA seed / TradingView): mean diff {np.nanmean(conv_diff):.4f}, "
          f"max {np.nanmax(conv_diff):.4f}")
    print(f"     after convergence (2nd half): mean diff {np.nanmean(late_diff):.4f}, "
          f"max {np.nanmax(late_diff):.4f}")

    # ---------- hand-check one bar ----------
    i = 8000
    w = close.iloc[i-19:i+1]
    m, s = w.mean(), w.std(ddof=1)
    print(f"  hand-check bar #{i} ({d['date'].iloc[i]}):")
    print(f"     BB  mid {m:.3f}/{d['bb_mid'].iloc[i]:.3f}  up {m+2*s:.3f}/{d['bb_upper'].iloc[i]:.3f}  "
          f"lo {m-2*s:.3f}/{d['bb_lower'].iloc[i]:.3f}")
    print(f"     RSI code {d['rsi'].iloc[i]:.3f}  | textbook-Wilder {rsi_txt[i]:.3f}")
    print()


if __name__ == "__main__":
    for label, path in FILES:
        verify(label, path)
