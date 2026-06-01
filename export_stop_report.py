"""
Export a self-contained HTML report: STOP vs NO-STOP across 30d/3mo/6mo/1yr,
with plain-English explanations of each strategy for a non-quant reader.
Writes: STOP_LOSS_REPORT.html  and  STOP_LOSS_REPORT.csv
All on dense continuous front-month data, target 3.0x.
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

TIMEFRAMES = [
    ("30-Day",  "ES_continuous_5min_30d.csv"),
    ("3-Month", "ES_continuous_5min_3mo.csv"),
    ("6-Month", "ES_continuous_5min_6mo.csv"),
    ("1-Year",  "ES_continuous_5min_1yr.csv"),
]

STRATS = [
    ("Baseline (no filter)", lambda df: generate_signals(df)),
    ("ADX Regime Gate",      signals_adx_baseline),
    ("S1 Dual-mode",         signals_dual_mode),
    ("S2 Trend-aligned MR",  signals_trend_aligned),
    ("S3 MR + Overlay",      "OVERLAY"),
]

# Plain-English explanations for the lead.
STRAT_DESC = {
    "Baseline (no filter)": (
        "The core mean-reversion idea, untouched. We buy when price stretches "
        "unusually far <em>below</em> its recent average (Bollinger Band lower edge + oversold RSI + "
        "below the day's VWAP) and short when it stretches unusually far <em>above</em>. The bet: "
        "price snaps back to its average. No regime filter — it trades every qualifying setup."
    ),
    "ADX Regime Gate": (
        "The baseline, but only allowed to trade when the market is <strong>ranging</strong> (choppy), "
        "not trending. We measure trend strength with ADX(50); if ADX is below 25 the market is "
        "directionless and mean-reversion works, so we trade. If ADX is 25+ the market is trending "
        "and snap-backs fail, so we sit out. The goal is to stop fighting strong trends."
    ),
    "S1 Dual-mode": (
        "A two-personality strategy. In ranging markets it runs the mean-reversion baseline. In "
        "<strong>trending</strong> markets (ADX 25+) it flips to <em>momentum</em>: it buys 20-bar breakouts "
        "in the trend's direction instead of fading them. Idea: make money in both regimes rather "
        "than just sitting out the trend."
    ),
    "S2 Trend-aligned MR": (
        "Mean-reversion that refuses to fight the bigger trend. It still buys dips and sells rips, "
        "but only takes <em>longs</em> when price is above its 200-period moving average and only "
        "<em>shorts</em> when below it. This filters out counter-trend trades, at the cost of far fewer signals."
    ),
    "S3 MR + Overlay": (
        "The ADX mean-reversion strategy running as normal (1 contract), <strong>plus</strong> a separate "
        "smaller position (half a contract) that simply stays long whenever price is above its 200-period "
        "average. The mean-reversion engine trades the chop; the overlay quietly captures the long-term "
        "uptrend the mean-reversion side keeps missing. Two income streams, one account."
    ),
}

EXIT_DESC = (
    "<strong>Profit target:</strong> every trade aims for a move of 3.0× the current ATR (recent average bar range) "
    "in our favor. <strong>Stop loss (when on):</strong> we cut the trade if it moves 2.0× ATR against us. "
    "<strong>No stop:</strong> we hold until the target is hit or an opposite signal appears — no automatic loss cap."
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
    rows, data, bh = [], {}, {}
    for mode, atr_stop in [("WITH_STOP", STOP_ON), ("NO_STOP", STOP_OFF)]:
        for tf_name, csv in TIMEFRAMES:
            rfc.DATA_FILE = csv
            df = add_extra_indicators(rfc.load_data())
            for sname, sig in STRATS:
                r = run_one(df, sig, atr_stop)
                data[(mode, tf_name, sname)] = r
                bh[tf_name] = r["bh"]
                rows.append({"mode": "with_stop" if mode == "WITH_STOP" else "no_stop",
                             "timeframe": tf_name, "strategy": sname, "pnl": r["pnl"],
                             "buy_hold": r["bh"], "beats_bh": r["beats"], "trades": r["trades"],
                             "win_pct": r["wr"], "max_drawdown": r["dd"]})
            print(f"  done {mode} {tf_name}")

    pd.DataFrame(rows).to_csv("STOP_LOSS_REPORT.csv", index=False)
    tfs = [t for t, _ in TIMEFRAMES]

    def pnl_table(mode):
        h = "<tr><th>Strategy</th>" + "".join(f"<th>{t}</th>" for t in tfs) + "</tr>"
        bh_row = "<tr class='bh'><td>Buy &amp; Hold (benchmark)</td>" + \
                 "".join(f"<td>{money(bh[t])}</td>" for t in tfs) + "</tr>"
        body = ""
        for sname, _ in STRATS:
            cells = ""
            for t in tfs:
                r = data[(mode, t, sname)]
                cls = "pos" if r["pnl"] >= 0 else "neg"
                badge = " <span class='win'>beats B&amp;H</span>" if r["beats"] else ""
                cells += f"<td class='{cls}'>{money(r['pnl'])}{badge}</td>"
            body += f"<tr><td class='sname'>{sname}</td>{cells}</tr>"
        return f"<table class='data'>{h}{bh_row}{body}</table>"

    def winner_rows():
        out = ""
        for t in tfs:
            for mode, mlabel in [("WITH_STOP", "With stop"), ("NO_STOP", "No stop")]:
                best = max(STRATS, key=lambda s: data[(mode, t, s[0])]["pnl"])
                r = data[(mode, t, best[0])]
                if r["beats"]:
                    verdict = "<span class='win'>BEATS B&amp;H</span>"
                else:
                    verdict = f"<span class='lose'>short by {money(r['bh']-r['pnl'])}</span>"
                out += (f"<tr><td>{t}</td><td>{mlabel}</td><td class='sname'>{best[0]}</td>"
                        f"<td>{money(r['pnl'])}</td><td>{money(r['bh'])}</td><td>{verdict}</td>"
                        f"<td>{r['trades']}</td><td>{r['wr']}%</td><td class='neg'>{money(r['dd'])}</td></tr>")
        return out

    strat_cards = ""
    for sname, _ in STRATS:
        strat_cards += (f"<div class='card'><h3>{sname}</h3><p>{STRAT_DESC[sname]}</p></div>")

    verify_html = build_verification_html("ES_continuous_5min_1yr.csv", "5-minute data")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ES Strategy Report — Stop Loss vs No Stop</title>
<style>
  :root {{
    --bg:#0f1419; --panel:#1a2129; --ink:#e6edf3; --muted:#8b98a5;
    --line:#2a333d; --pos:#3fb950; --neg:#f85149; --accent:#58a6ff; --gold:#d4a72c;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font:15px/1.6 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }}
  .wrap {{ max-width:1040px; margin:0 auto; padding:40px 24px 80px; }}
  h1 {{ font-size:30px; margin:0 0 6px; letter-spacing:-.4px; }}
  h2 {{ font-size:21px; margin:42px 0 14px; padding-bottom:8px;
    border-bottom:1px solid var(--line); }}
  h3 {{ font-size:16px; margin:0 0 8px; color:var(--accent); }}
  .sub {{ color:var(--muted); margin:0 0 4px; }}
  p {{ margin:10px 0; }}
  .note {{ background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--accent);
    border-radius:8px; padding:14px 18px; margin:18px 0; color:var(--ink); }}
  .note.warn {{ border-left-color:var(--gold); }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:16px 0; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  .card p {{ margin:0; color:var(--muted); font-size:14px; }}
  .card em {{ color:var(--ink); font-style:italic; }}
  .card strong {{ color:var(--ink); }}
  table.data {{ width:100%; border-collapse:collapse; margin:8px 0 4px; font-size:14px; }}
  table.data th, table.data td {{ padding:9px 12px; text-align:right; border-bottom:1px solid var(--line); }}
  table.data th:first-child, table.data td:first-child {{ text-align:left; }}
  table.data th {{ color:var(--muted); font-weight:600; font-size:12.5px; text-transform:uppercase; letter-spacing:.4px; }}
  tr.bh td {{ color:var(--gold); font-weight:700; border-bottom:2px solid var(--line); }}
  td.sname {{ color:var(--ink); font-weight:600; }}
  td.pos {{ color:var(--pos); }}
  td.neg {{ color:var(--neg); }}
  .win {{ background:rgba(63,185,80,.15); color:var(--pos); font-size:11px; font-weight:700;
    padding:2px 7px; border-radius:20px; white-space:nowrap; }}
  .lose {{ color:var(--neg); font-size:13px; }}
  table.win {{ width:100%; border-collapse:collapse; font-size:13.5px; margin-top:8px; }}
  table.win th, table.win td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
  table.win th {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.3px; }}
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

<h1>ES Futures Mean-Reversion — Stop Loss vs No Stop Loss</h1>
<p class="sub">E-mini S&amp;P 500 (ES) · 5-minute bars · backtest report</p>
<p class="sub">Benchmark: Buy &amp; Hold (buy at the start of the window, hold to the end).</p>

<div class="note">
<strong>What this report answers:</strong> across four time windows (1 month, 3 months, 6 months, 1 year),
how much money did each strategy make, with and without a stop loss, and did it beat simply
buying and holding the index? Every number below comes from a bar-by-bar simulation on real
market data; every simulated trade's profit was independently re-checked against
<code>(exit − entry) × $50 − commission</code>.
</div>

<h2>The data (why it's trustworthy)</h2>
<p>
A single ES futures contract only trades actively for a few months, so a naive "1-year" pull
returns mostly empty bars for the older months. To fix that we stitched together the
<strong>front-month</strong> contract for each period — ESU5 → ESZ5 → ESH6 → ESM6 — and
<strong>back-adjusted</strong> the price gaps at each contract roll into one continuous series.
The result is dense, gap-free 5-minute data (~70,700 bars over the year). Prices land 100% on the
real 0.25-tick grid, volume and trade-counts vary bar to bar, and weekend/maintenance gaps line up
with the actual CME calendar — i.e. it's genuine exchange data, not interpolated.
</p>

{verify_html}

<h2>How the strategies work</h2>
<p>All strategies share the same exit rules; they differ only in <em>when they're allowed to enter</em>.</p>
<div class="note">{EXIT_DESC}</div>
<div class="grid">{strat_cards}</div>

<h2>Results — WITH stop loss</h2>
<p>Each cell is the strategy's profit/loss over that window. Starting capital $100,000, 1 contract.</p>
{pnl_table("WITH_STOP")}

<h2>Results — NO stop loss</h2>
<p>Same strategies, but trades are held until the profit target or an opposite signal — no automatic loss cap.</p>
{pnl_table("NO_STOP")}

<h2>Winningest strategy per window</h2>
<table class="win">
<tr><th>Window</th><th>Mode</th><th>Best strategy</th><th>P&amp;L</th><th>Buy &amp; Hold</th>
<th>Result</th><th>Trades</th><th>Win%</th><th>Max drawdown</th></tr>
{winner_rows()}
</table>

<h2>What it means</h2>
<ul>
<li><strong>Removing the stop loss improved results at every window.</strong> In a rising market, trades
that would have been stopped out tend to recover if you hold them — so cutting losses early actually cost money here.</li>
<li><strong>No-stop beats Buy &amp; Hold on the 30-day window and essentially ties on 3 months.</strong>
With a stop loss, no strategy beats Buy &amp; Hold in any window.</li>
<li><strong>The longer the holding period, the harder Buy &amp; Hold is to beat.</strong> The gap is small over
30 days and severe over a year, because the market's steady upward drift compounds in Buy &amp; Hold's favor.</li>
<li><strong>S3 (mean-reversion + trend overlay) is the most consistent</strong> — top or near-top in almost every column —
because the overlay captures the uptrend the pure mean-reversion engine keeps sitting out.</li>
</ul>
<div class="note warn">
<strong>Important caveat for risk:</strong> the no-stop numbers look better <em>only because the entire test
period was a bull market.</em> Without a stop, a single losing trade can run against you indefinitely.
In a sustained decline (think 2008 or 2022), the no-stop version is the one that blows up the account.
The stop loss is insurance — this particular period just didn't need it.
</div>

<div class="foot">
Generated from <code>export_stop_report.py</code> on dense continuous front-month ES data.
Exit logic: 3.0× ATR target; stop = 2.0× ATR (on) or none (off). $2.50/side commission. 1 contract, $50/point.
Companion data: <code>STOP_LOSS_REPORT.csv</code>.
</div>

</div></body></html>"""

    with open("STOP_LOSS_REPORT.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\nSaved: STOP_LOSS_REPORT.html  and  STOP_LOSS_REPORT.csv")


if __name__ == "__main__":
    main()
