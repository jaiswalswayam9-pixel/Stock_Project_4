# =============================================================================
# QuantumForecast AI — fetch_top20_data.py
# Data pipeline: Read CSV → detect top N → download via yfinance
# → feature engineering → save to CSV + SQLite
# =============================================================================

import os
import sqlite3
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
DB_PATH    = os.path.join(BASE_DIR, "quantumforecast.db")
CSV_INPUT  = os.path.join(BASE_DIR, "stock_score_2026-05-26.csv")
CSV_RAW    = os.path.join(DATA_DIR, "stock_prices.csv")
CSV_PROC   = os.path.join(DATA_DIR, "processed_stock_data.csv")
TOP20_CSV  = os.path.join(BASE_DIR, "top20_stocks.csv")

os.makedirs(DATA_DIR, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
PERIOD        = "5y"          # 5 years of historical data
INTERVAL      = "1d"          # Daily OHLCV

# ── Test Mode ─────────────────────────────────────────────────────────────────
# Set TEST_MODE = True  → quick run with top 5 stocks (faster validation)
# Set TEST_MODE = False → full production run with top 20 stocks
TEST_MODE = False


# =============================================================================
# 1. Read and detect columns from the market-cap CSV
# =============================================================================
def load_market_cap_csv(path: str) -> pd.DataFrame:
    """
    Read the provided stock CSV and auto-detect the ticker and market-cap columns.
    Returns a DataFrame sorted by market cap descending.
    """
    print(f"[INFO] Reading market-cap CSV: {path}")
    df = pd.read_csv(path)

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Auto-detect ticker column
    ticker_col = None
    for col in df.columns:
        if col.lower() in ["ticker", "symbol", "stock", "tick"]:
            ticker_col = col
            break
    if ticker_col is None:
        ticker_col = df.columns[0]   # fallback: first column

    # Auto-detect market cap column
    mktcap_col = None
    for col in df.columns:
        if "mkt" in col.lower() or "market" in col.lower() or "cap" in col.lower():
            mktcap_col = col
            break
    if mktcap_col is None:
        # Try numeric columns
        for col in df.columns[1:]:
            if pd.api.types.is_numeric_dtype(df[col]):
                mktcap_col = col
                break

    print(f"[INFO] Detected ticker column : '{ticker_col}'")
    print(f"[INFO] Detected market-cap col: '{mktcap_col}'")

    df[mktcap_col] = pd.to_numeric(df[mktcap_col], errors="coerce")
    df = df.dropna(subset=[mktcap_col])
    df = df.sort_values(by=mktcap_col, ascending=False).reset_index(drop=True)

    # Rename for consistency
    df = df.rename(columns={ticker_col: "Symbol", mktcap_col: "MarketCap"})

    # Keep Company column if it exists
    for col in df.columns:
        if "company" in col.lower() or "name" in col.lower():
            df = df.rename(columns={col: "Company"})
            break

    return df


# =============================================================================
# 2. Select top N stocks (skip duplicates like GOOG/GOOGL, BRK-A/BRK-B)
# =============================================================================
def select_top_stocks(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Select top N unique companies by market cap.
    Skips ticker variants of the same company.
    """
    seen_companies = set()
    selected = []

    for _, row in df.iterrows():
        if len(selected) >= top_n:
            break

        ticker = str(row["Symbol"]).strip()

        # Skip known problematic tickers
        if ticker in ["GOOG", "BRK-A"]:   # prefer GOOGL and BRK-B
            continue

        company = str(row.get("Company", ticker)).strip()
        # Deduplicate by company name (first 10 chars)
        company_key = company[:10].lower()

        if company_key not in seen_companies:
            seen_companies.add(company_key)
            selected.append(row)

    top_df = pd.DataFrame(selected).reset_index(drop=True)
    print(f"\n[INFO] Top {len(top_df)} Stocks Selected:")
    for i, row in top_df.iterrows():
        print(f"  {i+1:2d}. {row['Symbol']:<8}  MarketCap: ${row['MarketCap']:,.0f}M")

    return top_df


# =============================================================================
# 3. Download historical price data via yfinance
# =============================================================================
def download_stock_data(tickers: list) -> pd.DataFrame:
    """
    Download 5 years of daily OHLCV data for each ticker using yfinance.
    Returns a combined DataFrame with a 'Symbol' column.
    """
    all_frames = []

    for ticker in tickers:
        print(f"[DOWNLOAD] {ticker} ...", end=" ")
        try:
            raw = yf.download(
                ticker,
                period=PERIOD,
                interval=INTERVAL,
                progress=False,
                auto_adjust=True,
            )

            if raw.empty or len(raw) < 60:
                print(f"SKIPPED (insufficient data: {len(raw)} rows)")
                continue

            # Flatten MultiIndex columns if present
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            raw = raw.reset_index()
            raw["Symbol"] = ticker
            raw.rename(columns={"Date": "Date"}, inplace=True)
            all_frames.append(raw)
            print(f"OK ({len(raw)} rows)")

        except Exception as e:
            print(f"ERROR — {e}")

    if not all_frames:
        raise RuntimeError("No valid stock data downloaded.")

    combined = pd.concat(all_frames, ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"])
    combined = combined.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    return combined


# =============================================================================
# 4. Feature Engineering
# =============================================================================
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI for a price series."""
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply comprehensive feature engineering per stock symbol.
    Generates: returns, MAs, EMAs, Bollinger Bands, RSI, MACD, lags.
    """
    frames = []

    for symbol, grp in df.groupby("Symbol"):
        grp = grp.copy().sort_values("Date").reset_index(drop=True)
        close = grp["Close"]

        # ── Returns ──────────────────────────────────────────────────────────
        grp["Daily_Return"]   = close.pct_change() * 100
        grp["Monthly_Return"] = close.pct_change(21) * 100

        # ── Simple Moving Averages ────────────────────────────────────────────
        for w in [20, 50, 200]:
            grp[f"SMA_{w}"] = close.rolling(window=w).mean()

        # ── Exponential Moving Averages ───────────────────────────────────────
        grp["EMA_12"] = close.ewm(span=12, adjust=False).mean()
        grp["EMA_26"] = close.ewm(span=26, adjust=False).mean()

        # ── Volatility ────────────────────────────────────────────────────────
        grp["Volatility_20"] = grp["Daily_Return"].rolling(window=20).std()

        # ── Bollinger Bands ───────────────────────────────────────────────────
        bb_mid  = close.rolling(20).mean()
        bb_std  = close.rolling(20).std()
        grp["BB_Upper"] = bb_mid + 2 * bb_std
        grp["BB_Lower"] = bb_mid - 2 * bb_std
        grp["BB_Width"] = grp["BB_Upper"] - grp["BB_Lower"]

        # ── RSI ───────────────────────────────────────────────────────────────
        grp["RSI_14"] = compute_rsi(close, 14)

        # ── MACD ──────────────────────────────────────────────────────────────
        grp["MACD"]        = grp["EMA_12"] - grp["EMA_26"]
        grp["MACD_Signal"] = grp["MACD"].ewm(span=9, adjust=False).mean()
        grp["MACD_Hist"]   = grp["MACD"] - grp["MACD_Signal"]

        # ── Lag Features ──────────────────────────────────────────────────────
        for lag in [1, 3, 5, 7]:
            grp[f"Close_Lag_{lag}"] = close.shift(lag)

        # ── Trend indicator ───────────────────────────────────────────────────
        grp["Trend"] = np.where(close > grp["SMA_50"], 1, -1)

        frames.append(grp)

    processed = pd.concat(frames, ignore_index=True)
    return processed


# =============================================================================
# 5. Save to SQLite database
# =============================================================================
def save_to_sqlite(stocks_df: pd.DataFrame, raw_df: pd.DataFrame, processed_df: pd.DataFrame):
    """Persist metadata, raw and processed data into SQLite."""
    print(f"\n[DB] Saving to SQLite: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    # ── stocks table ──────────────────────────────────────────────────────────
    stocks_df.to_sql("stocks", conn, if_exists="replace", index=False)
    print(f"  [OK] stocks metadata: {len(stocks_df)} rows")

    # ── stock_prices table ────────────────────────────────────────────────────
    raw_df.to_sql("stock_prices", conn, if_exists="replace", index=False)
    print(f"  [OK] stock_prices: {len(raw_df)} rows")

    # ── processed_data table ─────────────────────────────────────────────────
    processed_df.to_sql("processed_data", conn, if_exists="replace", index=False)
    print(f"  [OK] processed_data: {len(processed_df)} rows")

    conn.close()


# =============================================================================
# 6. Main pipeline
# =============================================================================
def main():
    print("=" * 60)
    print("  QuantumForecast AI — Data Pipeline")
    print("=" * 60)

    top_n = 5 if TEST_MODE else 20
    mode_label = "TEST (Top 5)" if TEST_MODE else "PRODUCTION (Top 20)"
    print(f"[MODE] {mode_label}")

    # Step 1: Load and rank market cap CSV
    mktcap_df = load_market_cap_csv(CSV_INPUT)

    # Step 2: Select top N
    top_df = select_top_stocks(mktcap_df, top_n)
    
    # Save CSV
    top_df.to_csv(TOP20_CSV, index=False)
    print(f"\n[SAVED] top20_stocks.csv")

    tickers = top_df["Symbol"].tolist()

    # Step 3: Download price data
    print(f"\n[INFO] Downloading 5-year historical data for {len(tickers)} stocks...")
    raw_df = download_stock_data(tickers)
    raw_df.to_csv(CSV_RAW, index=False)
    print(f"\n[SAVED] data/stock_prices.csv  ({len(raw_df)} rows)")

    # Step 4: Feature engineering
    print("\n[INFO] Running feature engineering...")
    processed_df = engineer_features(raw_df)
    processed_df.to_csv(CSV_PROC, index=False)
    print(f"[SAVED] data/processed_stock_data.csv  ({len(processed_df)} rows)")

    # Step 5: Save to SQLite
    # Format metadata columns properly
    stocks_metadata = top_df[["Symbol", "Company", "MarketCap"]].copy()
    save_to_sqlite(stocks_metadata, raw_df, processed_df)

    print("\n[DONE] Data pipeline complete!")
    print(f"  Stocks Tracked : {len(tickers)}")
    print(f"  Raw Rows       : {len(raw_df)}")
    print(f"  Processed Rows : {len(processed_df)}")
    print(f"  Database Path  : {DB_PATH}")


if __name__ == "__main__":
    main()
