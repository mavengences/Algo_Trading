"""
Fetch a DENSE 1-year ES 5-min series by chunking requests.

IBKR caps how far back a single 5-min request returns dense bars, so a one-shot
'1 Y' request comes back sparse for older months. This walks backward in small
windows (each well inside IBKR's limit), then stitches + dedupes into one series.
"""

from ib_insync import IB, Future, util
from datetime import datetime, timedelta
import time
import sys
import pandas as pd

IB_HOST   = "127.0.0.1"
IB_PORT   = 7496
CLIENT_ID = 997                 # fresh id to avoid 'already in use'
CONTRACT  = "202609"           # ESU6
BAR_SIZE  = "5 mins"
CHUNK_DUR = "20 D"             # per-request window (dense at 5-min)
NUM_CHUNKS = 19                # 19 * 20D ~= 380 days, covers a full year
PAUSE_SEC = 2.0                # be polite to IBKR pacing limits
OUTPUT    = "ES_202609_5min_1yr_DENSE.csv"


def main():
    ib = IB()
    print(f"Connecting to IBKR {IB_HOST}:{IB_PORT} clientId={CLIENT_ID} ...")
    ib.connect(IB_HOST, IB_PORT, clientId=CLIENT_ID)
    if not ib.isConnected():
        print("ERROR: could not connect", file=sys.stderr)
        sys.exit(1)
    print("Connected.")

    c = Future(symbol="ES", lastTradeDateOrContractMonth=CONTRACT,
               exchange="CME", currency="USD")
    qc = ib.qualifyContracts(c)
    if not qc:
        print("ERROR: could not qualify contract", file=sys.stderr)
        sys.exit(1)
    contract = qc[0]
    print(f"Qualified: {contract.localSymbol}  expiry {contract.lastTradeDateOrContractMonth}")

    frames = []
    end_dt = ""    # empty = now
    for i in range(NUM_CHUNKS):
        label = end_dt if end_dt else "now"
        print(f"  [{i+1}/{NUM_CHUNKS}] requesting {CHUNK_DUR} of {BAR_SIZE} ending {label} ...", flush=True)
        try:
            bars = ib.reqHistoricalData(
                contract,
                endDateTime=end_dt,
                durationStr=CHUNK_DUR,
                barSizeSetting=BAR_SIZE,
                whatToShow="TRADES",
                useRTH=False,
                formatDate=1,
                keepUpToDate=False,
            )
        except Exception as e:
            print(f"      chunk failed: {e}")
            bars = None

        if not bars:
            print("      no bars returned; stopping early.")
            break

        df = util.df(bars)
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df)
        earliest = df["date"].min()
        print(f"      got {len(df)} bars  ({earliest} -> {df['date'].max()})")

        # next chunk ends just before this chunk's earliest bar
        # IBKR endDateTime format: 'YYYYMMDD HH:MM:SS'
        next_end = (earliest - timedelta(minutes=1)).strftime("%Y%m%d %H:%M:%S")
        end_dt = next_end
        time.sleep(PAUSE_SEC)

    if not frames:
        print("ERROR: no data fetched", file=sys.stderr)
        ib.disconnect()
        sys.exit(1)

    full = pd.concat(frames, ignore_index=True)
    before = len(full)
    full = full.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    print(f"\nStitched {before} raw rows -> {len(full)} unique bars after dedupe.")

    full["symbol"]   = contract.localSymbol
    full["bar_size"] = BAR_SIZE
    cols = ["date", "symbol", "open", "high", "low", "close", "volume",
            "average", "barCount", "bar_size"]
    cols = [c for c in cols if c in full.columns] + \
           [c for c in full.columns if c not in cols]
    full = full[cols]

    full.to_csv(OUTPUT, index=False)
    print(f"Saved: {OUTPUT}")
    print(f"Range: {full['date'].min()} -> {full['date'].max()}")
    print("\nBars per month:")
    print(full.groupby(full["date"].dt.to_period("M")).size().to_string())

    ib.disconnect()
    print("\nDisconnected.")


if __name__ == "__main__":
    main()
