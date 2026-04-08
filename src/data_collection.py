"""
Phase 2: Data Collection
- Stock data via yfinance for AAPL (aligned to news coverage: 2021-01-01 to 2024-11-27)
- News sentiment data from Kaggle dataset (frankossai/apple-stock-aapl-historical-financial-news-data)
"""

import os
import pandas as pd
import yfinance as yf
import kagglehub


def download_stock_data(
    ticker: str = "AAPL",
    start: str = "2021-01-01",
    end: str = "2024-11-28",
    save_dir: str = "data/raw",
) -> pd.DataFrame:
    """
    Download OHLCV stock data from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    start, end : str
        Date range in YYYY-MM-DD format.
    save_dir : str
        Directory to save the raw CSV.

    Returns
    -------
    pd.DataFrame
        Raw stock price data with Date as index.
    """
    print(f"[DATA] Downloading {ticker} stock data from {start} to {end} ...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    # Flatten multi-level columns if present (yfinance >= 0.2.28)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Strip timezone info to avoid tz-aware vs tz-naive comparison issues
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{ticker}_stock.csv")
    df.to_csv(path)
    print(f"[DATA] Saved stock data -> {path}  ({len(df)} rows)")
    print(f"[DATA] Stock date range: {df.index.min().date()} to {df.index.max().date()}")
    return df


def download_news_data(
    save_dir: str = "data/raw",
    filter_from: str = "2021-01-01",
) -> pd.DataFrame:
    """
    Download the Apple financial news dataset from Kaggle and filter from 2021 onwards.

    The dataset contains columns including:
        - Date (publication date)
        - Headline
        - Sentiment_Polarity (compound sentiment score, -1 to +1)
        - Sentiment_Negative, Sentiment_Neutral, Sentiment_Positive

    Parameters
    ----------
    save_dir : str
        Directory to save the filtered CSV.
    filter_from : str
        Only keep articles from this date onward.

    Returns
    -------
    pd.DataFrame
        News data filtered from 2021 onwards.
    """
    print("[DATA] Downloading Kaggle news dataset ...")

    # Download dataset via kagglehub
    dataset_path = kagglehub.dataset_download(
        "frankossai/apple-stock-aapl-historical-financial-news-data"
    )
    print(f"[DATA] Kaggle dataset downloaded to: {dataset_path}")

    # Find the CSV file(s) in the downloaded directory
    csv_files = []
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.endswith(".csv"):
                csv_files.append(os.path.join(root, f))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in downloaded dataset at {dataset_path}"
        )

    print(f"[DATA] Found CSV files: {csv_files}")

    # Read the first (and likely only) CSV
    df = pd.read_csv(csv_files[0])
    print(f"[DATA] Raw news data: {len(df)} rows, columns: {list(df.columns)}")

    # Standardize date column
    date_col = None
    for col in df.columns:
        if "date" in col.lower():
            date_col = col
            break

    if date_col is None:
        raise ValueError(
            f"No date column found. Available columns: {list(df.columns)}"
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    # Strip timezone info if present
    if df[date_col].dt.tz is not None:
        df[date_col] = df[date_col].dt.tz_localize(None)
    df = df.dropna(subset=[date_col])

    # Filter from 2021 onwards (skip sparse 2020 data)
    df = df[df[date_col] >= pd.Timestamp(filter_from)].copy()
    df = df.sort_values(date_col).reset_index(drop=True)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "aapl_news_filtered.csv")
    df.to_csv(path, index=False)
    print(f"[DATA] Saved filtered news data -> {path}  ({len(df)} rows)")
    print(f"[DATA] News date range: {df[date_col].min().date()} to {df[date_col].max().date()}")

    # Show coverage summary
    yearly = df[date_col].dt.year.value_counts().sort_index()
    for yr, cnt in yearly.items():
        print(f"[DATA]   {yr}: {cnt} articles ({cnt/365:.1f}/day)")

    return df


if __name__ == "__main__":
    stock_df = download_stock_data()
    news_df = download_news_data()
    print("\n[DATA] Collection complete.")
    print(f"  Stock data shape : {stock_df.shape}")
    print(f"  News data shape  : {news_df.shape}")




