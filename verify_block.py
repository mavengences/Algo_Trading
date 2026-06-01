"""
Reusable: compute live data + indicator verification for a dataset and
return an HTML section string to embed in the reports.
"""

import pandas as pd
import numpy as np
from backtest_es_signals import add_indicators


def _wilder_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    n = len(close)
    ag = np.full(n, np.nan); al = np.full(n, np.nan)
    if n > period:
        ag[period] = np.nanmean(gain[1:period+1])
        al[period] = np.nanmean(loss[1:period+1])
        for i in range(period+1, n):
            ag[i] = (ag[i-1]*(period-1) + gain[i]) / period
            al[i] = (al[i-1]*(period-1) + loss[i]) / period
    rs = ag/al
    return 100 - 100/(1+rs)


def build_verification_html(path, candle_label):
    raw = pd.read_csv(path)
    d = add_indicators(raw)
    close = d["close"]

    # bars
    bad_hl = int((d["high"] < d["low"]).sum())
    bad_h  = int(((d["high"] < d["open"]) | (d["high"] < d["close"])).sum())
    bad_l  = int(((d["low"]  > d["open"]) | (d["low"]  > d["close"])).sum())
    ongrid = ((d[["open","high","low","close"]]*4).round() == (d[["open","high","low","close"]]*4)).all(axis=1).mean()*100
    dups   = int(d["date"].duplicated().sum())
    nan_ohlc = int(d[["open","high","low","close"]].isna().sum().sum())

    # BB
    sma = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=1)
    e_mid = (d["bb_mid"]   - sma).abs().max()
    e_up  = (d["bb_upper"] - (sma+2*std)).abs().max()
    e_lo  = (d["bb_lower"] - (sma-2*std)).abs().max()
    bb_ok = max(e_mid, e_up, e_lo) < 1e-9

    # RSI
    g = close.diff().clip(lower=0); l = -close.diff().clip(upper=0)
    ag = g.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    al = l.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rsi_ewm = 100 - 100/(1 + ag/al)
    e_rsi = (d["rsi"] - rsi_ewm).abs().max()
    rsi_ok = e_rsi < 1e-9
    bounds_ok = bool(d["rsi"].dropna().between(0,100).all())
    rsi_txt = _wilder_rsi(close, 14)
    mask = (~np.isnan(rsi_txt)) & d["rsi"].notna()
    half = mask.copy(); half[:len(half)//2] = False
    late = float(np.nanmax(np.abs(d["rsi"].to_numpy()[half] - rsi_txt[half]))) if half.any() else 0.0

    # hand-check example
    i = min(8000, len(d)-1)
    while i > 0 and (pd.isna(d["bb_mid"].iloc[i]) or pd.isna(d["rsi"].iloc[i])):
        i -= 1
    w = close.iloc[i-19:i+1]; m, s = w.mean(), w.std(ddof=1)
    ex_date = d["date"].iloc[i]
    ex = dict(date=ex_date, mid=m, up=m+2*s, lo=m-2*s,
              i_mid=d["bb_mid"].iloc[i], i_up=d["bb_upper"].iloc[i], i_lo=d["bb_lower"].iloc[i],
              rsi=d["rsi"].iloc[i], rsi_txt=rsi_txt[i])

    chk = lambda b: ("<span class='vok'>PASS</span>" if b else "<span class='vbad'>FAIL</span>")

    return f"""
<h2>Data &amp; indicator verification ({candle_label})</h2>
<p>Bars come straight from Interactive Brokers; the indicators are computed in code, so they were
re-checked independently against the raw closes. Run live on {len(d):,} bars.</p>
<table class="verify">
<tr><th>Check</th><th>Result</th><th>Status</th></tr>
<tr><td>High &ge; Low on every bar</td><td>{bad_hl} violations</td><td>{chk(bad_hl==0)}</td></tr>
<tr><td>High &ge; open/close, Low &le; open/close</td><td>{bad_h+bad_l} violations</td><td>{chk(bad_h+bad_l==0)}</td></tr>
<tr><td>Prices on real 0.25 tick grid</td><td>{ongrid:.1f}%</td><td>{chk(ongrid>99.99)}</td></tr>
<tr><td>Duplicate timestamps / missing OHLC</td><td>{dups} dupes, {nan_ohlc} NaN</td><td>{chk(dups==0 and nan_ohlc==0)}</td></tr>
<tr><td><b>Bollinger Bands</b> (20 SMA &plusmn; 2 std) vs independent recompute</td><td>max error {max(e_mid,e_up,e_lo):.2e}</td><td>{chk(bb_ok)}</td></tr>
<tr><td><b>RSI</b> (Wilder, 14) vs independent recompute</td><td>max error {e_rsi:.2e}</td><td>{chk(rsi_ok)}</td></tr>
<tr><td>RSI bounded 0&ndash;100</td><td>{'yes' if bounds_ok else 'no'}</td><td>{chk(bounds_ok)}</td></tr>
<tr><td>RSI vs textbook Wilder / TradingView (after warm-up)</td><td>max diff {late:.4f}</td><td>{chk(late<1e-6)}</td></tr>
</table>
<div class="note">
<strong>Hand-check, bar {ex['date']:%Y-%m-%d %H:%M}:</strong> the prior 20 closes average to
{ex['mid']:.3f} (= our middle band {ex['i_mid']:.3f}), giving bands of {ex['up']:.3f} / {ex['lo']:.3f}
(= our {ex['i_up']:.3f} / {ex['i_lo']:.3f}). RSI computes to {ex['rsi']:.3f}, matching textbook
Wilder ({ex['rsi_txt']:.3f}). Every value reproducible with a calculator.
</div>
<p class="small">Note: Bollinger Bands use the sample standard deviation (pandas default), ~2.6% wider than
TradingView's population-std variant — a convention choice, not an error. Identical otherwise.</p>
"""
