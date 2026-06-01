"""
Second report: 1-MINUTE candles, 30-day window only, stop vs no-stop.
Same strategies and exit logic as the 5-minute report, for direct comparison.
Writes: STOP_LOSS_REPORT_1MIN_30D.html  and  STOP_LOSS_REPORT_1MIN_30D.csv
"""

import pandas as pd
import warnings

from backtest_es_signals import generate_signals, backtest_strategy
import run_filter_comparison as rfc
from strategy_comparison import (
    add_extra_indicators, signals_adx_baseline, signals_dual_mode,
    signals_trend_aligned, compute_trend_overlay,
)
from verify_block import build_verification_html

warnings.filterwarnings("ignore")

ATR_TARGET = 3.0
STOP_ON    = 2.0
STOP_OFF   = 9999.0
DATA_FILE  = "ES_30d_1min_frontmonth.csv"
TF_LABEL   = "30-Day (1-minute candles)"

STRATS = [
    ("Baseline (no filter)", lambda df: generate_signals(df)),
    ("ADX Regime Gate",      signals_adx_baseline),
    ("S1 Dual-mode",         signals_dual_mode),
    ("S2 Trend-aligned MR",  signals_trend_aligned),
    ("S3 MR + Overlay",      "OVERLAY"),
]

STRAT_DESC = {
    "Baseline (no filter)": (
        "The core mean-reversion idea, untouched. We buy when price stretches "
        "unusually far <em>below</em> its recent average (Bollinger Band lower edge + oversold RSI + "
        "below the day's VWAP) and short when it stretches far <em>above</em>. The bet: price snaps "
        "back to its average. No regime filter — it trades every qualifying setup."
    ),
    "ADX Regime Gate": (
        "The baseline, but only allowed to trade when the market is <strong>ranging</strong> (choppy), "
        "not trending. We measure trend strength with ADX(50); below 25 = directionless (trade), "
        "25+ = trending (sit out). The goal is to stop fighting strong trends."
    ),
    "S1 Dual-mode": (
        "A two-personality strategy. In ranging markets it runs the mean-reversion baseline. In "
        "<strong>trending</strong> markets (ADX 25+) it flips to <em>momentum</em> — buying 20-bar "
        "breakouts in the trend's direction instead of fading them."
    ),
    "S2 Trend-aligned MR": (
        "Mean-reversion that refuses to fight the bigger trend. It only takes <em>longs</em> when price "
        "is above its 200-period moving average and <em>shorts</em> only when below it — fewer trades, "
        "but none against the trend."
    ),
    "S3 MR + Overlay": (
        "The ADX mean-reversion strategy as normal (1 contract), <strong>plus</strong> a smaller position "
        "(half a contract) that stays long whenever price is above its 200-period average. The "
        "mean-reversion engine trades the chop; the overlay captures the uptrend it keeps missing."
    ),
}

EXIT_DESC = (
    "<strong>Profit target:</strong> 3.0× the current ATR (recent average bar range) in our favor. "
    "<strong>Stop loss (when on):</strong> exit if price moves 2.0× ATR against us. "
    "<strong>No stop:</strong> hold until target or opposite signal — no automatic loss cap. "
    "Note: ATR is now measured on 1-minute bars, so targets and stops are tighter in absolute points "
    "than the 5-minute version."
)


def run_one(df, sig, atr_stop):
    if sig == "OVERLAY":
        d   = signals_adx_baseline(df.copy())
        out = backtest_strategy(d, atr_stop=atr_stop, atr_target=ATR_TARGET)
        overlay, _ = compute_trend_overlay(df)
        pnl = out["net_portfolio"].iloc[-1] - 100_000 + overlay.iloc[-1]
    else:
        d   = sig(df.copy())
        out = backtest_strategy(d, atr_stop=atr_stop, atr_target=ATR_TARGET)
        pnl = out["net_portfolio"].iloc[-1] - 100_000
    bh    = out["buy_hold_capital"].iloc[-1] - 100_000
    exits = out[out["trade_action"].str.contains("EXIT", na=False)]
    n     = len(exits)
    wins  = (exits["trade_pnl"] > 0).sum()
    wr    = wins / n * 100 if n > 0 else 0.0
    dd    = (out["net_portfolio"] - out["net_portfolio"].cummax()).min()
    return dict(pnl=round(pnl), bh=round(bh), trades=n,
                wr=round(wr, 1), dd=round(dd), beats=bool(pnl > bh))


def money(v):
    return ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"


def main():
    rfc.DATA_FILE = DATA_FILE
    df = add_extra_indicators(rfc.load_data())
    nbars = len(df)
    rng = (df["date"].min(), df["date"].max())

    data, rows, bh = {}, [], None
    for mode, atr_stop in [("WITH_STOP", STOP_ON), ("NO_STOP", STOP_OFF)]:
        for sname, sig in STRATS:
            r = run_one(df, sig, atr_stop)
            data[(mode, sname)] = r
            bh = r["bh"]
            rows.append({"mode": "with_stop" if mode == "WITH_STOP" else "no_stop",
                         "candle": "1min", "timeframe": "30-Day", "strategy": sname,
                         "pnl": r["pnl"], "buy_hold": r["bh"], "beats_bh": r["beats"],
                         "trades": r["trades"], "win_pct": r["wr"], "max_drawdown": r["dd"]})
        print(f"  done {mode}")

    pd.DataFrame(rows).to_csv("STOP_LOSS_REPORT_1MIN_30D.csv", index=False)

    def pnl_table(mode):
        h = "<tr><th>Strategy</th><th>P&amp;L (30 days)</th><th>Trades</th><th>Win %</th><th>Max drawdown</th></tr>"
        body = (f"<tr class='bh'><td>Buy &amp; Hold (benchmark)</td><td>{money(bh)}</td>"
                f"<td>—</td><td>—</td><td>—</td></tr>")
        for sname, _ in STRATS:
            r = data[(mode, sname)]
            cls = "pos" if r["pnl"] >= 0 else "neg"
            badge = " <span class='win'>beats B&amp;H</span>" if r["beats"] else ""
            body += (f"<tr><td class='sname'>{sname}</td><td class='{cls}'>{money(r['pnl'])}{badge}</td>"
                     f"<td>{r['trades']}</td><td>{r['wr']}%</td><td class='neg'>{money(r['dd'])}</td></tr>")
        return f"<table class='data'>{h}{body}</table>"

    strat_cards = "".join(
        f"<div class='card'><h3>{s}</h3><p>{STRAT_DESC[s]}</p></div>" for s, _ in STRATS)

    verify_html = build_verification_html(DATA_FILE, "1-minute data")

    # winners
    wrows = ""
    for mode, mlabel in [("WITH_STOP", "With stop"), ("NO_STOP", "No stop")]:
        best = max(STRATS, key=lambda s: data[(mode, s[0])]["pnl"])
        r = data[(mode, best[0])]
        verdict = ("<span class='win'>BEATS B&amp;H</span>" if r["beats"]
                   else f"<span class='lose'>short by {money(r['bh']-r['pnl'])}</span>")
        wrows += (f"<tr><td>{mlabel}</td><td class='sname'>{best[0]}</td><td>{money(r['pnl'])}</td>"
                  f"<td>{money(r['bh'])}</td><td>{verdict}</td><td>{r['trades']}</td>"
                  f"<td>{r['wr']}%</td><td class='neg'>{money(r['dd'])}</td></tr>")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ES Strategy Report — 1-Minute Candles, 30 Days</title>
<style>
  :root {{ --bg:#0f1419; --panel:#1a2129; --ink:#e6edf3; --muted:#8b98a5;
    --line:#2a333d; --pos:#3fb950; --neg:#f85149; --accent:#58a6ff; --gold:#d4a72c; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.6 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }}
  .wrap {{ max-width:1040px; margin:0 auto; padding:40px 24px 80px; }}
  h1 {{ font-size:30px; margin:0 0 6px; letter-spacing:-.4px; }}
  h2 {{ font-size:21px; margin:42px 0 14px; padding-bottom:8px; border-bottom:1px solid var(--line); }}
  h3 {{ font-size:16px; margin:0 0 8px; color:var(--accent); }}
  .sub {{ color:var(--muted); margin:0 0 4px; }}
  p {{ margin:10px 0; }}
  .pill {{ display:inline-block; background:rgba(88,166,255,.15); color:var(--accent);
    font-size:12px; font-weight:700; padding:3px 10px; border-radius:20px; margin-bottom:14px; }}
  .note {{ background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--accent);
    border-radius:8px; padding:14px 18px; margin:18px 0; }}
  .note.warn {{ border-left-color:var(--gold); }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:16px 0; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  .card p {{ margin:0; color:var(--muted); font-size:14px; }}
  .card em {{ color:var(--ink); font-style:italic; }} .card strong {{ color:var(--ink); }}
  table.data {{ width:100%; border-collapse:collapse; margin:8px 0 4px; font-size:14px; }}
  table.data th, table.data td {{ padding:9px 12px; text-align:right; border-bottom:1px solid var(--line); }}
  table.data th:first-child, table.data td:first-child {{ text-align:left; }}
  table.data th {{ color:var(--muted); font-weight:600; font-size:12.5px; text-transform:uppercase; letter-spacing:.4px; }}
  tr.bh td {{ color:var(--gold); font-weight:700; border-bottom:2px solid var(--line); }}
  td.sname {{ color:var(--ink); font-weight:600; }}
  td.pos {{ color:var(--pos); }} td.neg {{ color:var(--neg); }}
  .win {{ background:rgba(63,185,80,.15); color:var(--pos); font-size:11px; font-weight:700;
    padding:2px 7px; border-radius:20px; white-space:nowrap; }}
  .lose {{ color:var(--neg); font-size:13px; }}
  table.winr {{ width:100%; border-collapse:collapse; font-size:13.5px; margin-top:8px; }}
  table.winr th, table.winr td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
  table.winr th {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.3px; }}
  ul {{ margin:10px 0; padding-left:22px; }} li {{ margin:6px 0; }}
  .foot {{ color:var(--muted); font-size:12.5px; margin-top:50px; border-top:1px solid var(--line); padding-top:16px; }}
  code {{ background:#0b0f14; padding:1px 6px; border-radius:4px; font-size:13px; color:var(--accent); }}
  table.verify {{ width:100%; border-collapse:collapse; font-size:13.5px; margin:10px 0; }}
  table.verify th, table.verify td {{ padding:8px 12px; border-bottom:1px solid var(--line); text-align:left; }}
  table.verify th {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.3px; }}
  table.verify td:last-child {{ text-align:right; }}
  .vok {{ background:rgba(63,185,80,.15); color:var(--pos); font-weight:700; font-size:11px; padding:2px 9px; border-radius:20px; }}
  .vbad {{ background:rgba(248,81,73,.15); color:var(--neg); font-weight:700; font-size:11px; padding:2px 9px; border-radius:20px; }}
  .small {{ color:var(--muted); font-size:12px; }}
</style></head><body><div class="wrap">

<span class="pill">REPORT 2 OF 2 · 1-MINUTE CANDLES</span>
<h1>ES Mean-Reversion — 1-Minute Candles, 30-Day Window</h1>
<p class="sub">E-mini S&amp;P 500 (ES) · <strong>1-minute</strong> bars · front-month ESM6 · {nbars:,} bars
({rng[0]:%b %d} – {rng[1]:%b %d, %Y})</p>
<p class="sub">Companion to the 5-minute report. Same strategies, same exit rules — only the candle size changed.</p>

<div class="note">
<strong>Why this report exists:</strong> a strategy that only works at one candle size is usually overfit.
Re-running on 1-minute candles (5× finer than the 5-minute report) tests whether the edge survives at
higher resolution. Finer candles mean more signals and faster reactions, but also more noise and — critically —
many more trades, so commissions bite harder.
</div>

{verify_html}

<h2>How the strategies work</h2>
<p>All strategies share the same exit rules; they differ only in <em>when they're allowed to enter</em>.</p>
<div class="note">{EXIT_DESC}</div>
<div class="grid">{strat_cards}</div>

<h2>Results — WITH stop loss</h2>
<p>Profit/loss over the 30-day window. Starting capital $100,000, 1 contract, $2.50/side commission.</p>
{pnl_table("WITH_STOP")}

<h2>Results — NO stop loss</h2>
<p>Same strategies, held until profit target or opposite signal — no automatic loss cap.</p>
{pnl_table("NO_STOP")}

<h2>Winningest strategy (30-day, 1-minute)</h2>
<table class="winr">
<tr><th>Mode</th><th>Best strategy</th><th>P&amp;L</th><th>Buy &amp; Hold</th><th>Result</th>
<th>Trades</th><th>Win%</th><th>Max drawdown</th></tr>
{wrows}
</table>

<h2>How to read this vs the 5-minute report</h2>
<ul>
<li><strong>Trade count jumps sharply</strong> on 1-minute candles — the strategy sees far more
short-lived extremes, so it trades much more often. Watch whether the extra trades add profit or just
add commission.</li>
<li><strong>Compare the same cell to the 5-minute report.</strong> If a strategy makes money at both
candle sizes, the edge is more likely real. If it only worked at 5-minute, that's a warning sign.</li>
<li><strong>Drawdowns and stop behavior change</strong> because ATR is smaller on 1-minute bars, so
stops and targets sit closer to entry — trades are cut or banked faster.</li>
</ul>
<div class="note warn">
<strong>Same risk caveat:</strong> this 30-day window sits inside a bull market, so no-stop results
flatter the strategy. Without a stop, one losing trade can run indefinitely. The stop loss is insurance
this particular month didn't happen to need.
</div>

<div class="foot">
Generated from <code>export_1min_report.py</code> on front-month ESM6 1-minute data ({nbars:,} bars).
Exit logic: 3.0× ATR target; stop = 2.0× ATR (on) or none (off). $2.50/side commission, 1 contract, $50/point.
Companion data: <code>STOP_LOSS_REPORT_1MIN_30D.csv</code>.
</div>

</div></body></html>"""

    with open("STOP_LOSS_REPORT_1MIN_30D.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\nSaved: STOP_LOSS_REPORT_1MIN_30D.html  and  STOP_LOSS_REPORT_1MIN_30D.csv")


if __name__ == "__main__":
    main()
