"""
Build a DENSE, back-adjusted continuous 1-year ES 5-min series.

ESU6 (Sep 2026) only became liquid ~Dec 2025, so it has no real trades before
then. The fix: fetch each quarterly contract during the window when IT was the
liquid front month, then stitch + back-adjust across rolls into one series.

ES expiries: 3rd Friday of Mar/Jun/Sep/Dec. Volume roll ~8 days prior.
Front-month windows used here:
  ESU5 (Sep 2025): up to 2025-09-11
  ESZ5 (Dec 2025): 2025-09-11 .. 2025-12-11
  ESH6 (Mar 2026): 2025-12-11 .. 2026-03-12
  ESM6 (Jun 2026): 2026-03-12 .. now
"""

from ib_insync import IB, Future, util
from datetime import datetime, timedelta
import time
import sys
import pandas as pd
import numpy as np

IB_HOST   = "127.0.0.1"
IB_PORT   = 7496
CLIENT_ID = 996
BAR_SIZE  = "5 mins"
CHUNK_DUR = "20 D"
PAUSE_SEC = 2.0
OUTPUT    = "ES_continuous_5min_1yr.csv"

# Each contract: (month code, end date for fetch, chunks to walk back, roll boundary that ENDS its front window)
# roll_end = the datetime at which we switch OFF this contract (None = newest, runs to 'now')
CONTRACTS = [
    {"month": "202509", "end": "20250915 23:59:00", "chunks": 7,  "front_end": "2025-09-11"},
    {"month": "202512", "end": "20251215 23:59:00", "chunks": 7,  "front_end": "2025-12-11"},
    {"month": "202603", "end": "20260316 23:59:00", "chunks": 7,  "front_end": "2026-03-12"},
    {"month": "202606", "end": "",                   "chunks": 7,  "front_end": None},  # newest, anchor
]


def fetch_contract(ib, month, end_dt, num_chunks):
    """Chunked dense fetch for one contract month, walking backward."""
    c = Future(symbol="ES", lastTradeDateOrContractMonth=month,
               exchange="CME", currency="USD", includeExpired=True)
    qc = ib.qualifyContracts(c)
    if not qc:
        print(f"    could not qualify ES {month}")
        return None
    contract = qc[0]
    print(f"  Fetching {contract.localSymbol} (ES {month}) ...")

    frames = []
    cur_end = end_dt
    for i in range(num_chunks):
        label = cur_end if cur_end else "now"
        try:
            bars = ib.reqHistoricalData(
                contract, endDateTime=cur_end, durationStr=CHUNK_DUR,
                barSizeSetting=BAR_SIZE, whatToShow="TRADES",
                useRTH=False, formatDate=1, keepUpToDate=False,
            )
        except Exception as e:
            print(f"    chunk {i+1} error: {e}")
            bars = None
        if not bars:
            print(f"    chunk {i+1} ending {label}: no data, stopping this contract")
            break
        df = util.df(bars)
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df)
        earliest = df["date"].min()
        print(f"    chunk {i+1}: {len(df)} bars ({earliest} -> {df['date'].max()})")
        cur_end = (earliest - timedelta(minutes=1)).strftime("%Y%m%d %H:%M:%S")
        time.sleep(PAUSE_SEC)

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    out["contract"] = contract.localSymbol
    return out


def main():
    ib = IB()
    print(f"Connecting {IB_HOST}:{IB_PORT} clientId={CLIENT_ID} ...")
    ib.connect(IB_HOST, IB_PORT, clientId=CLIENT_ID)
    if not ib.isConnected():
        print("ERROR: not connected", file=sys.stderr); sys.exit(1)
    print("Connected.\n")

    data = {}
    for spec in CONTRACTS:
        df = fetch_contract(ib, spec["month"], spec["end"], spec["chunks"])
        if df is not None:
            data[spec["month"]] = df
            print(f"  -> {spec['month']}: {len(df)} bars "
                  f"({df['date'].min()} -> {df['date'].max()})\n")
        else:
            print(f"  -> {spec['month']}: NO DATA\n")

    ib.disconnect()
    print("Disconnected.\n")

    # ---- Assemble continuous series, newest->oldest, with back-adjustment ----
    order = [s["month"] for s in CONTRACTS if s["month"] in data]
    if not order:
        print("ERROR: no contract data at all", file=sys.stderr); sys.exit(1)

    spec_by_month = {s["month"]: s for s in CONTRACTS}

    # slice each contract to its front-month window
    slices = {}
    prev_front_end = None  # the start boundary = previous contract's front_end
    # build start boundaries: a contract's window starts where the previous (older) one ended.
    starts = {}
    for i, m in enumerate(order):
        starts[m] = spec_by_month[order[i-1]]["front_end"] if i > 0 else None

    for m in order:
        df = data[m].copy()
        start = starts[m]
        end   = spec_by_month[m]["front_end"]
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["date"] < pd.Timestamp(end)]
        slices[m] = df.reset_index(drop=True)
        print(f"  window {m}: {len(slices[m])} bars "
              f"[{start or 'open'} .. {end or 'now'})")

    # back-adjust: anchor = newest contract (last in order), offset 0.
    # walk to older contracts, adding cumulative gap measured at each roll boundary.
    cum_offset = 0.0
    adj = {}
    for i in range(len(order) - 1, -1, -1):
        m = order[i]
        df = slices[m].copy()
        df[["open", "high", "low", "close"]] += cum_offset
        adj[m] = df
        # compute gap to the NEXT-OLDER contract at the boundary that starts THIS contract
        if i > 0:
            older = order[i-1]
            boundary = pd.Timestamp(starts[m])  # == older's front_end
            new_df = data[m]; old_df = data[older]
            # last common timestamp at/just before boundary present in both raw feeds
            common = pd.Index(new_df["date"]).intersection(pd.Index(old_df["date"]))
            common = common[common <= boundary]
            if len(common):
                ts = common.max()
                new_px = new_df.loc[new_df["date"] == ts, "close"].iloc[0]
                old_px = old_df.loc[old_df["date"] == ts, "close"].iloc[0]
                gap = (new_px + cum_offset) - old_px
                print(f"  roll {older}->{m} @ {ts}: new {new_px:.2f} old {old_px:.2f} "
                      f"=> back-adjust older by {gap:+.2f}")
                cum_offset = gap
            else:
                # No exact overlap (older contract's data ends before newer's begins).
                # Fall back to nearest-edge prices: older's last close vs newer's first
                # close near the boundary. Removes the contract basis; small drift error
                # from the data gap is negligible vs the ~50-100pt basis.
                old_edge = old_df[old_df["date"] <= boundary]
                new_edge = new_df[new_df["date"] >= boundary]
                if len(old_edge) and len(new_edge):
                    old_ts = old_edge["date"].max()
                    new_ts = new_edge["date"].min()
                    old_px = old_edge.loc[old_edge["date"] == old_ts, "close"].iloc[0]
                    new_px = new_edge.loc[new_edge["date"] == new_ts, "close"].iloc[0]
                    gap = (new_px + cum_offset) - old_px
                    print(f"  roll {older}->{m}: NO overlap; nearest-edge bridge "
                          f"old {old_px:.2f}@{old_ts} -> new {new_px:.2f}@{new_ts} "
                          f"=> back-adjust older by {gap:+.2f}")
                    cum_offset = gap
                else:
                    print(f"  roll {older}->{m}: NO overlap and no edge data, "
                          f"offset unchanged (possible price jump)")

    full = pd.concat([adj[m] for m in order], ignore_index=True)
    full = full.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Trim to a clean 1-year window (the oldest contract fetched extra history).
    one_year_start = pd.Timestamp("2025-05-31")
    full = full[full["date"] >= one_year_start].reset_index(drop=True)

    full["symbol"]   = "ES_CONT"
    full["bar_size"] = BAR_SIZE
    cols = ["date", "symbol", "open", "high", "low", "close", "volume",
            "average", "barCount", "bar_size", "contract"]
    cols = [c for c in cols if c in full.columns] + \
           [c for c in full.columns if c not in cols]
    full = full[cols]

    full.to_csv(OUTPUT, index=False)
    print(f"\nSaved: {OUTPUT}")
    print(f"Total bars: {len(full)}")
    print(f"Range: {full['date'].min()} -> {full['date'].max()}")
    print("\nBars per month:")
    print(full.groupby(full["date"].dt.to_period("M")).size().to_string())


if __name__ == "__main__":
    main()
