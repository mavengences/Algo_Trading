"""
Individual filter comparison — tests each of 8 filters independently
against the baseline on the 6-month ES dataset.

Timestamps in the data are US/Central Time (CME Globex convention).
  RTH open:  08:30 CT
  RTH close: 15:15 CT
  Session resumes: 17:00 CT (5 PM CT after maintenance break)
"""

import pandas as pd
import numpy as np
import warnings
from datetime import time as dtime

from backtest_es_signals import (
    add_indicators, generate_signals, backtest_strategy, calculate_atr
)

warnings.filterwarnings("ignore")

DATA_FILE  = "ES_202609_5min_6mo.csv"
ATR_STOP   = 2.0
ATR_TARGET = 1.5

# ---------------------------------------------------------------------------
# ADX helper (not in base file)
# ---------------------------------------------------------------------------

def calculate_adx(df, period=50):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    up   = high - high.shift(1)
    down = low.shift(1) - low

    plus_dm  = pd.Series(np.where((up > down)   & (up   > 0), up,   0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up)   & (down > 0), down, 0.0), index=df.index)

    alpha = 1 / period
    tr_s     = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / tr_s
    minus_di = 100 * minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / tr_s

    denom = (plus_di + minus_di).replace(0, np.nan)
    dx    = 100 * (plus_di - minus_di).abs() / denom
    adx   = dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    return adx


# ---------------------------------------------------------------------------
# Load data and pre-compute every indicator all 8 filters need
# ---------------------------------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_FILE)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = add_indicators(df)          # BB, RSI, VWAP, ATR (all base signals)
    df["date"] = pd.to_datetime(df["date"])

    # ---- Filter 1: time helpers ----
    df["bar_time"] = df["date"].dt.time
    df["bar_hour"] = df["date"].dt.hour

    # ---- Filter 2: volume exhaustion ----
    df["vol_avg20"]   = df["volume"].rolling(20).mean()
    df["vol_ratio"]   = df["volume"] / df["vol_avg20"]
    bar_range         = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_pct"]   = (df["close"] - df["low"]) / bar_range  # 0=low, 1=high

    # ---- Filter 3: ADX regime ----
    df["adx50"] = calculate_adx(df, period=50)

    # ---- Filter 4: ATR ratio ----
    df["atr50"]     = calculate_atr(df, period=50)
    df["atr_ratio"] = df["atr"] / df["atr50"]

    # ---- Filter 5: VWAP std bands ----
    # Running variance: E[X²] - E[X]²  (volume-weighted, session-reset)
    typical = (df["high"] + df["low"] + df["close"]) / 3
    df["tpv2"]       = typical ** 2 * df["volume"]
    df["cum_tpv2"]   = df.groupby("session_date")["tpv2"].cumsum()
    df["vwap_var"]   = (df["cum_tpv2"] / df["cum_volume"]) - df["vwap"] ** 2
    df["vwap_sband"] = np.sqrt(df["vwap_var"].clip(lower=0))

    # ---- Filter 6: prior-day VPOC ----
    vpoc_by_day = (
        df.groupby("session_date")
          .apply(lambda x: x.loc[x["volume"].idxmax(), "close"])
          .to_dict()
    )
    dates       = sorted(vpoc_by_day.keys())
    prior_vpoc  = {d: vpoc_by_day[dates[i - 1]] for i, d in enumerate(dates) if i > 0}
    df["prior_vpoc"] = df["session_date"].map(prior_vpoc)

    # ---- Filter 7: HMM (fitted rolling, month-boundary refit) ----
    df["hmm_state"]   = np.nan
    df["hmm_ranging"] = False
    try:
        from hmmlearn.hmm import GaussianHMM

        log_ret    = np.log(df["close"] / df["close"].shift(1)).fillna(0)
        roll_vol   = log_ret.rolling(20).std().fillna(0)
        features   = np.column_stack([log_ret.values, roll_vol.values])
        LOOKBACK   = 150
        last_month = None
        model      = None

        for i in range(LOOKBACK, len(df)):
            cur_month = df["date"].iloc[i].month
            if cur_month != last_month:
                window = features[max(0, i - LOOKBACK): i]
                try:
                    m = GaussianHMM(n_components=3, covariance_type="diag",
                                    n_iter=200, tol=1e-3, random_state=42)
                    m.fit(window)
                    model      = m
                    last_month = cur_month
                except Exception:
                    pass

            if model is not None:
                feat_row  = features[i: i + 1]
                state     = int(model.predict(feat_row)[0])
                # Label states by mean return magnitude: lowest abs mean = ranging
                means      = model.means_[:, 0]
                sorted_states = np.argsort(np.abs(means))  # smallest abs mean = most ranging
                range_s    = int(sorted_states[0])
                df.at[df.index[i], "hmm_state"]   = float(state)
                df.at[df.index[i], "hmm_ranging"] = bool(state == range_s)

        print("  HMM: fitted successfully")
    except Exception as e:
        print(f"  HMM: skipped ({e})")

    # ---- Filter 8: session momentum (first ~30-min of RTH) ----
    # RTH open = 08:30 CT. Use close of 09:00 CT bar vs prior RTH close (15:15 CT).
    rth_open_close = (
        df[df["bar_time"] == dtime(9, 0)]
        .groupby("session_date")["close"].first()
        .rename("morning_close").reset_index()
    )
    # Prior-day RTH close shifted forward one session
    prior_close_by_date = (
        df[df["bar_time"] == dtime(15, 15)]
        .groupby("session_date")["close"].first()
        .rename("prior_rth_close")
    )
    date_index   = sorted(prior_close_by_date.index.tolist())
    date_to_next = {d: date_index[i + 1] for i, d in enumerate(date_index[:-1])}
    prior_close_shifted = (
        prior_close_by_date.reset_index()
        .assign(session_date=lambda x: x["session_date"].map(date_to_next))
        .dropna(subset=["session_date"])
    )
    session_bias = rth_open_close.merge(prior_close_shifted, on="session_date", how="left")
    session_bias["morning_return"] = (
        (session_bias["morning_close"] - session_bias["prior_rth_close"])
        / session_bias["prior_rth_close"]
    )
    # bias: +1 = long-biased PM, -1 = short-biased PM, 0 = neutral
    session_bias["session_bias"] = np.where(
        session_bias["morning_return"] < -0.002, 1,
        np.where(session_bias["morning_return"] > 0.002, -1, 0)
    )
    bias_map = session_bias.set_index("session_date")["session_bias"].to_dict()
    df["session_bias"] = df["session_date"].map(bias_map).fillna(0).astype(int)

    return df


# ---------------------------------------------------------------------------
# Baseline signals (no extra filter)
# ---------------------------------------------------------------------------

def base_signals(df):
    return generate_signals(df)


# ---------------------------------------------------------------------------
# Filter 1 — Time of Day
# Disable entries during open auction (08:30-09:00 CT) and
# pre-close window (14:30-15:00 CT) when directional flow dominates.
# ---------------------------------------------------------------------------

def filter_time_of_day(df):
    df = generate_signals(df)
    bt = df["bar_time"]
    avoid = (
        ((bt >= dtime(8, 30)) & (bt < dtime(9,  0))) |
        ((bt >= dtime(14,30)) & (bt < dtime(15, 0)))
    )
    df.loc[avoid, "buy_signal"]  = 0
    df.loc[avoid, "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Filter 2 — Volume Exhaustion
# Only enter when the bar shows above-average volume with price closing in
# the direction of the expected reversion (upper half = long, lower = short).
# Avoids "catching a falling knife" on low-volume, still-directional bars.
# ---------------------------------------------------------------------------

def filter_volume_exhaustion(df):
    df = generate_signals(df)
    vol_ok       = df["vol_ratio"] > 1.2
    upper_half   = df["close_pct"] > 0.5
    lower_half   = df["close_pct"] < 0.5
    df.loc[~(vol_ok & upper_half), "buy_signal"]  = 0
    df.loc[~(vol_ok & lower_half), "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Filter 3 — ADX Regime Gate
# ADX(50) < 25 = ranging market → enable mean-reversion entries.
# ADX(50) >= 25 = trending → disable. Uses slope-free directional strength
# so it doesn't conflict with BB-lower entries the way EMA direction did.
# ---------------------------------------------------------------------------

def filter_adx_regime(df):
    df = generate_signals(df)
    ranging = df["adx50"] < 25
    df.loc[~ranging, "buy_signal"]  = 0
    df.loc[~ranging, "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Filter 4 — ATR Ratio (Volatility Expansion)
# ATR(14)/ATR(50) > 1.2 means short-term volatility is expanding relative
# to the baseline — a sign of trending/breakout conditions. Disable entries.
# ---------------------------------------------------------------------------

def filter_atr_ratio(df):
    df = generate_signals(df)
    low_vol = df["atr_ratio"] < 1.2
    df.loc[~low_vol, "buy_signal"]  = 0
    df.loc[~low_vol, "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Filter 5 — VWAP Std Bands
# Require price to be at VWAP ± 1.5 std devs (not just above/below VWAP).
# More extreme = statistically rarer = higher mean-reversion probability.
# Cuts trade count significantly while keeping the highest-quality setups.
# ---------------------------------------------------------------------------

def filter_vwap_bands(df):
    df = generate_signals(df)
    lower_band = df["vwap"] - 1.5 * df["vwap_sband"]
    upper_band = df["vwap"] + 1.5 * df["vwap_sband"]
    df.loc[df["close"] >= lower_band, "buy_signal"]  = 0
    df.loc[df["close"] <= upper_band, "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Filter 6 — Prior Day VPOC Proximity
# Only trade near the prior session's highest-volume price. VPOC acts as a
# structural mean-reversion anchor — price statistically returns to VPOC.
# Entries far from VPOC are more likely to be in price-discovery mode.
# ---------------------------------------------------------------------------

def filter_vpoc_proximity(df):
    df = generate_signals(df)
    near_vpoc = (df["prior_vpoc"].notna()) & (
        (df["close"] - df["prior_vpoc"]).abs() < 2 * df["atr"]
    )
    df.loc[~near_vpoc, "buy_signal"]  = 0
    df.loc[~near_vpoc, "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Filter 7 — Hidden Markov Model (3-state regime)
# States: trending-up / ranging / trending-down.
# Mean-reversion entries enabled only in the ranging state.
# Model is refitted monthly on a 150-bar rolling window using
# log-returns + rolling volatility as features.
# ---------------------------------------------------------------------------

def filter_hmm(df):
    df = generate_signals(df)
    if df["hmm_ranging"].any():
        df.loc[~df["hmm_ranging"], "buy_signal"]  = 0
        df.loc[~df["hmm_ranging"], "sell_signal"] = 0
    else:
        print("    (HMM filter: no ranging states detected, signals unchanged)")
    return df


# ---------------------------------------------------------------------------
# Filter 8 — Session Momentum Bias
# If ES opened strongly up (first 30-min return > +0.2%), afternoon mean-
# reversion favors shorts. If opened strongly down (< -0.2%), favors longs.
# PM trades (after 12:00 CT) are filtered to match the session bias.
# Pre-noon trades are unaffected (session bias not yet reliable).
# ---------------------------------------------------------------------------

def filter_session_momentum(df):
    df = generate_signals(df)
    is_pm   = df["bar_hour"] >= 12
    bias    = df["session_bias"]

    # In PM: if short-biased session (-1), suppress longs
    df.loc[is_pm & (bias == -1), "buy_signal"]  = 0
    # In PM: if long-biased session (+1), suppress shorts
    df.loc[is_pm & (bias == 1),  "sell_signal"] = 0
    return df


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

FILTERS = [
    ("Baseline (no filter)",       base_signals),
    ("Filter 1: Time of Day",      filter_time_of_day),
    ("Filter 2: Volume Exhaustion",filter_volume_exhaustion),
    ("Filter 3: ADX Regime Gate",  filter_adx_regime),
    ("Filter 4: ATR Ratio",        filter_atr_ratio),
    ("Filter 5: VWAP Std Bands",   filter_vwap_bands),
    ("Filter 6: VPOC Proximity",   filter_vpoc_proximity),
    ("Filter 7: HMM Regime",       filter_hmm),
    ("Filter 8: Session Momentum", filter_session_momentum),
]


def run_test(base_df, filter_fn):
    df = filter_fn(base_df.copy())
    df = backtest_strategy(df, atr_stop=ATR_STOP, atr_target=ATR_TARGET)

    pnl     = df["net_portfolio"].iloc[-1] - 100_000
    bh      = df["buy_hold_capital"].iloc[-1] - 100_000
    exits   = df[df["trade_action"].str.contains("EXIT", na=False)]
    n       = len(exits)
    wins    = (exits["trade_pnl"] > 0).sum()
    wr      = wins / n * 100 if n > 0 else 0.0
    dd      = (df["net_portfolio"] - df["net_portfolio"].cummax()).min()
    buys    = df["buy_signal"].sum()
    sells   = df["sell_signal"].sum()
    return dict(pnl=pnl, bh=bh, trades=n, wr=wr, dd=dd,
                signals=int(buys + sells), beats=pnl > bh)


def print_table(results):
    W = 32
    print()
    print("=" * 100)
    print("FILTER COMPARISON — 6-MONTH ES BACKTEST  (Dec 10 2025 – May 27 2026)")
    print("=" * 100)
    hdr = f"{'Filter':<{W}}  {'P&L':>9}  {'B&H':>9}  {'Beats?':>6}  {'Trades':>7}  {'Win%':>6}  {'MaxDD':>10}  {'Signals':>8}"
    print(hdr)
    print("-" * 100)
    baseline_pnl = results[0]["pnl"]
    for (label, _), r in zip(FILTERS, results):
        edge   = "YES" if r["beats"] else "NO"
        delta  = r["pnl"] - baseline_pnl
        d_str  = f"({'+' if delta >= 0 else ''}{delta:,.0f})" if delta != 0 else ""
        row = (
            f"{label:<{W}}  "
            f"${r['pnl']:>8,.0f}  "
            f"${r['bh']:>8,.0f}  "
            f"{edge:>6}  "
            f"{r['trades']:>7}  "
            f"{r['wr']:>5.1f}%  "
            f"${r['dd']:>9,.0f}  "
            f"{r['signals']:>8}"
        )
        if delta != 0:
            row += f"  {d_str}"
        print(row)
    print("=" * 100)
    print()

    # Best filter recommendation
    best = max(results[1:], key=lambda x: x["pnl"])
    best_label = FILTERS[results.index(best)][0]
    print(f"Best single filter: {best_label}  =>  ${best['pnl']:,.0f} P&L")
    print()


if __name__ == "__main__":
    print(f"Loading {DATA_FILE} ...")
    base_df = load_data()
    print(f"  {len(base_df):,} bars loaded")
    print()

    results = []
    for label, fn in FILTERS:
        print(f"Running: {label} ...")
        r = run_test(base_df, fn)
        results.append(r)

    print_table(results)
