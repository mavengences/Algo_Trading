from ib_insync import IB, Future, util
from datetime import datetime
import argparse
import sys
import os
import pandas as pd

IB_HOST = "127.0.0.1"
IB_PORT = 7496
IB_CLIENT_ID = 999


def connect_ib():
    print(f"Connecting to IBKR at {IB_HOST}:{IB_PORT} with clientId={IB_CLIENT_ID}...")
    
    ib = IB()
    ib.connect(
        IB_HOST,
        IB_PORT,
        clientId=IB_CLIENT_ID
    )
    
    if not ib.isConnected():
        raise RuntimeError("Failed to connect to IBKR.")
    
    print("Connected to IBKR.")
    return ib


def qualify_es_contract(ib, contract_month="202609"):
    contract = Future(
        symbol="ES",
        lastTradeDateOrContractMonth=contract_month,
        exchange="CME",
        currency="USD"
    )
    
    print(f"Qualifying ES {contract_month} futures contract...")
    qualified = ib.qualifyContracts(contract)
    
    if not qualified:
        raise RuntimeError(f"Could not qualify ES {contract_month} contract. Make sure you have market data subscription.")
    
    contract = qualified[0]
    
    print("Qualified contract:")
    print(f"  Symbol: {contract.symbol}")
    print(f"  Local Symbol: {contract.localSymbol}")
    print(f"  Expiry: {contract.lastTradeDateOrContractMonth}")
    print(f"  Exchange: {contract.exchange}")
    
    return contract


def fetch_es_minute_bars(ib, contract, duration="14 D", bar_size="1 min", use_rth=False):
    print(f"\nFetching ES {bar_size} bars for duration: {duration}")
    print(f"useRTH={use_rth} (Regular Trading Hours only)")
    
    try:
        bars = ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow="TRADES",
            useRTH=use_rth,
            formatDate=1,
            keepUpToDate=False
        )
        
        if not bars:
            raise RuntimeError(
                "No bars returned. Common issues:\n"
                "  1. No market data subscription for ES futures\n"
                "  2. TWS/Gateway not logged in\n"
                "  3. Contract specifications incorrect\n"
                "  4. Outside trading hours with useRTH=True"
            )
        
        df = util.df(bars)
        
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        df['symbol'] = contract.localSymbol
        df['bar_size'] = bar_size
        
        column_order = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 
                       'average', 'barCount', 'bar_size']
        existing_cols = [col for col in column_order if col in df.columns]
        other_cols = [col for col in df.columns if col not in existing_cols]
        df = df[existing_cols + other_cols]
        
        print(f"Successfully fetched {len(df)} bars")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        
        return df
        
    except Exception as e:
        raise RuntimeError(f"Failed to fetch historical data: {e}")


def save_to_csv(df, base_filename=None):
    if base_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ES_futures_1min_{timestamp}.csv"
    else:
        filename = base_filename
    
    df.to_csv(filename, index=False)
    print(f"\nData saved to: {os.path.abspath(filename)}")
    return filename


def main():
    parser = argparse.ArgumentParser(
        description="Fetch ES futures minute bar data from IBKR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fetch last 14 days of 1-minute data (full session)
  python fetch_es_data.py
  
  # Fetch last 7 days of 1-minute data
  python fetch_es_data.py --duration "7 D"
  
  # Fetch 30 days of 5-minute data (RTH only)
  python fetch_es_data.py --duration "30 D" --bar-size "5 mins" --rth
  
  # Fetch data for specific contract month
  python fetch_es_data.py --contract-month "202612" --duration "10 D"
  
  # Save to specific file
  python fetch_es_data.py --output "es_data_202609.csv"
        """
    )
    
    parser.add_argument(
        "--duration",
        default="14 D",
        help="IBKR duration string (e.g., '7 D', '30 D', '1 M'). Default: '14 D'"
    )
    
    parser.add_argument(
        "--bar-size",
        default="1 min",
        choices=["1 min", "2 mins", "3 mins", "5 mins", "10 mins", "15 mins", "30 mins", "1 hour"],
        help="Bar size for historical data. Default: '1 min'"
    )
    
    parser.add_argument(
        "--rth",
        action="store_true",
        help="Fetch Regular Trading Hours only (9:30 AM - 4:15 PM ET). Default is full session (includes overnight)"
    )
    
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV file path. If not specified, auto-generates filename with timestamp"
    )
    
    parser.add_argument(
        "--contract-month",
        default="202609",
        help="Contract month in YYYYMM format (e.g., '202609' for Sep 2026). Default: '202609'"
    )
    
    parser.add_argument(
        "--host",
        default=IB_HOST,
        help=f"IBKR TWS/Gateway host. Default: {IB_HOST}"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=IB_PORT,
        help=f"IBKR TWS/Gateway port. Default: {IB_PORT}"
    )
    
    parser.add_argument(
        "--client-id",
        type=int,
        default=IB_CLIENT_ID,
        help=f"Client ID. Default: {IB_CLIENT_ID}"
    )
    
    args = parser.parse_args()
    
    ib = None
    
    try:
        ib = connect_ib()
        contract = qualify_es_contract(ib, args.contract_month)
        df = fetch_es_minute_bars(
            ib=ib,
            contract=contract,
            duration=args.duration,
            bar_size=args.bar_size,
            use_rth=args.rth
        )
        
        print("\n" + "="*60)
        print("DATA SUMMARY")
        print("="*60)
        print(f"Symbol: {contract.localSymbol}")
        print(f"Contract: {args.contract_month}")
        print(f"Bar Size: {args.bar_size}")
        print(f"Duration: {args.duration}")
        print(f"Trading Hours: {'RTH Only' if args.rth else 'Full Session'}")
        print(f"Total Bars: {len(df)}")
        print(f"Date Range: {df['date'].min()} to {df['date'].max()}")
        
        print("\n" + "="*60)
        print("FIRST 5 ROWS")
        print("="*60)
        print(df.head())
        
        print("\n" + "="*60)
        print("LAST 5 ROWS")
        print("="*60)
        print(df.tail())
        
        save_to_csv(df, args.output)
        
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
        
    finally:
        if ib is not None and ib.isConnected():
            ib.disconnect()
            print("\nDisconnected from IBKR.")


if __name__ == "__main__":
    main()