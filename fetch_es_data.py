from ib_insync import IB, Future, util
from datetime import datetime
import argparse
import sys
import os
import pandas as pd


IB_HOST = "127.0.0.1"
IB_PORT = 7496
IB_CLIENT_ID = 999

ES_CONTRACT_MONTH = "202609"


def connect_ib():
    print(f"Connecting to IBKR at {IB_HOST}:{IB_PORT} with clientId={IB_CLIENT_ID}...")

    ib = IB()
    ib.connect(
        IB_HOST,
        IB_PORT,
        clientId=IB_CLIENT_ID,
        readonly=True
    )

    if not ib.isConnected():
        raise RuntimeError("Failed to connect to IBKR.")

    print("Connected.")
    print(ib.positions())

    return ib


def qualify_es_contract(ib):
    contract = Future(
        symbol="ES",
        lastTradeDateOrContractMonth=ES_CONTRACT_MONTH,
        exchange="CME",
        currency="USD"
    )

    print(f"Qualifying ES contract month {ES_CONTRACT_MONTH}...")
    qualified = ib.qualifyContracts(contract)

    if not qualified:
        raise RuntimeError(f"Could not qualify ES contract for {ES_CONTRACT_MONTH}.")

    contract = qualified[0]

    print("Qualified contract:")
    print(contract)
    print(f"Local symbol: {contract.localSymbol}")
    print(f"Expiry/month: {contract.lastTradeDateOrContractMonth}")

    return contract


def fetch_historical_chunk(ib, contract, end_datetime, duration, bar_size, use_rth):
    print(
        f"Fetching chunk ending at: {end_datetime or 'now'} | "
        f"duration={duration} | barSize={bar_size}"
    )

    bars = ib.reqHistoricalData(
        contract,
        endDateTime=end_datetime,
        durationStr=duration,
        barSizeSetting=bar_size,
        whatToShow="TRADES",
        useRTH=use_rth,
        formatDate=1,
        keepUpToDate=False
    )

    if not bars:
        print("No bars returned for this chunk.")
        return pd.DataFrame()

    df = util.df(bars)

    if df.empty:
        return df

    return df


def fetch_all_data_one_csv(ib, contract, days, chunk_days, bar_size, use_rth):
    all_dfs = []

    end_datetime = ""
    days_remaining = days

    while days_remaining > 0:
        this_chunk_days = min(chunk_days, days_remaining)
        duration = f"{this_chunk_days} D"

        df = fetch_historical_chunk(
            ib=ib,
            contract=contract,
            end_datetime=end_datetime,
            duration=duration,
            bar_size=bar_size,
            use_rth=use_rth
        )

        if df.empty:
            break

        all_dfs.append(df)

        oldest_time = pd.to_datetime(df["date"]).min()
        end_datetime = oldest_time.strftime("%Y%m%d %H:%M:%S")

        print(f"Chunk rows: {len(df)}")
        print(f"Oldest timestamp in chunk: {oldest_time}")
        print()

        days_remaining -= this_chunk_days

        # Small pause to reduce IBKR pacing issues.
        ib.sleep(2)

    if not all_dfs:
        raise RuntimeError(
            "No data returned. Check CME market data permissions and TWS/Gateway login."
        )

    combined = pd.concat(all_dfs, ignore_index=True)

    desired_cols = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "average",
        "barCount"
    ]

    existing_cols = [c for c in desired_cols if c in combined.columns]
    other_cols = [c for c in combined.columns if c not in existing_cols]
    combined = combined[existing_cols + other_cols]

    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.drop_duplicates(subset=["date"])
    combined = combined.sort_values("date").reset_index(drop=True)

    return combined


def normalize_bar_size(input_value):
    """
    Allows:
      --bar-size 1
      --bar-size 1min
      --bar-size "1 min"
      --bar-size 5
      --bar-size 5min
      --bar-size "5 mins"
    """

    value = str(input_value).strip().lower().replace(" ", "")

    if value in ["1", "1m", "1min", "1mins", "1minute"]:
        return "1 min"

    if value in ["5", "5m", "5min", "5mins", "5minute", "5minutes"]:
        return "5 mins"

    raise ValueError(
        "Invalid --bar-size. Use 1, 1min, '1 min', 5, 5min, or '5 mins'."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fetch ES September 2026 bars from IBKR and save all data into one CSV."
    )

    parser.add_argument(
        "--days",
        type=int,
        default=14,
        help="Number of calendar days to fetch. Default: 14."
    )

    parser.add_argument(
        "--chunk-days",
        type=int,
        default=7,
        help="Days per IBKR request chunk. Default: 7."
    )

    parser.add_argument(
        "--bar-size",
        default="5 mins",
        help="Candle size: 1, 1min, '1 min', 5, 5min, or '5 mins'. Default: '5 mins'."
    )

    parser.add_argument(
        "--rth",
        action="store_true",
        help="Fetch regular trading hours only. Default is full futures session."
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Default auto-generates one file."
    )

    args = parser.parse_args()

    try:
        bar_size = normalize_bar_size(args.bar_size)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output_file = args.output
    else:
        today = datetime.now().strftime("%Y%m%d")
        clean_bar = bar_size.replace(" ", "")
        output_file = f"ES_{ES_CONTRACT_MONTH}_{clean_bar}_{args.days}D_{today}.csv"

    ib = None

    try:
        ib = connect_ib()

        contract = qualify_es_contract(ib)

        df = fetch_all_data_one_csv(
            ib=ib,
            contract=contract,
            days=args.days,
            chunk_days=args.chunk_days,
            bar_size=bar_size,
            use_rth=args.rth
        )

        df.to_csv(output_file, index=False)

        print()
        print("=" * 60)
        print(f"Saved ONE CSV file: {os.path.abspath(output_file)}")
        print(f"Bar size: {bar_size}")
        print(f"Total rows saved: {len(df)}")
        print(f"First timestamp: {df['date'].min()}")
        print(f"Last timestamp:  {df['date'].max()}")
        print("=" * 60)
        print()
        print(df.tail())

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()
            print("Disconnected from IBKR.")


if __name__ == "__main__":
    main()