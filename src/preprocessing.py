"""
Phase 3: Data Preprocessing
- Handle missing values (forward fill)
- Compute log returns
- Align sentiment and stock dates (left join to preserve all trading days)
- Aggregate daily sentiment score
- Fill missing sentiment with rolling average
"""

import os
import numpy as np
import pandas as pd


def preprocess_stock(stock_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean stock data and compute log returns.

    Steps:
        1. Forward-fill any missing prices.
        2. Compute log returns: log(Close_t / Close_{t-1}).
        3. Drop the first row (NaN return).

    Parameters
    ----------
    stock_df : pd.DataFrame
        Raw stock data with Date index and 'Close' column.

    Returns
    -------
    pd.DataFrame
        Stock data with added 'log_return' column.
    """
    df = stock_df.copy()

    # Ensure Date is the index
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")

    df.index = pd.to_datetime(df.index)

    # Forward fill missing values
    missing_before = df.isnull().sum().sum()
    df = df.ffill()
    missing_after = df.isnull().sum().sum()
    print(f"[PREPROCESS] Forward fill: {missing_before} -> {missing_after} missing values")

    # Compute log returns
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))

    # Drop first row (NaN from shift)
    df = df.iloc[1:]
    print(f"[PREPROCESS] Computed log returns. Shape: {df.shape}")
    return df


def aggregate_daily_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate news sentiment to daily level.

    The Kaggle dataset contains per-article sentiment scores.
    We compute the mean sentiment polarity per day, plus additional
    statistics (std, min, max) for richer features.

    Parameters
    ----------
    news_df : pd.DataFrame
        News data with date and sentiment columns.

    Returns
    -------
    pd.DataFrame
        Daily aggregated sentiment with Date index.
    """
    df = news_df.copy()

    # Identify the date column
    date_col = None
    for col in df.columns:
        if "date" in col.lower():
            date_col = col
            break

    if date_col is None:
        raise ValueError(f"No date column found. Columns: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df["Date"] = df[date_col].dt.normalize()  # Strip time, keep date only

    # Identify sentiment column(s)
    sentiment_col = None
    for col in df.columns:
        if "polarity" in col.lower() or "sentiment_polarity" in col.lower():
            sentiment_col = col
            break

    if sentiment_col is None:
        # Fallback: look for any column with 'sentiment' in name
        for col in df.columns:
            if "sentiment" in col.lower() and df[col].dtype in ["float64", "float32", "int64"]:
                sentiment_col = col
                break

    if sentiment_col is None:
        raise ValueError(
            f"No sentiment polarity column found. Columns: {list(df.columns)}"
        )

    print(f"[PREPROCESS] Using sentiment column: '{sentiment_col}'")

    # Also check for granular sentiment columns
    neg_col = next((c for c in df.columns if "negative" in c.lower() or c.lower() == "sentiment_neg"), None)
    neu_col = next((c for c in df.columns if "neutral" in c.lower() or c.lower() == "sentiment_neu"), None)
    pos_col = next((c for c in df.columns if "positive" in c.lower() or c.lower() == "sentiment_pos"), None)

    # Build aggregation dict with multiple statistics
    agg_dict = {}
    rename_map = {}

    # Mean sentiment (primary)
    agg_dict["sentiment_score"] = pd.NamedAgg(column=sentiment_col, aggfunc="mean")
    # Std dev of sentiment within day (disagreement measure)
    agg_dict["sentiment_intraday_std"] = pd.NamedAgg(column=sentiment_col, aggfunc="std")
    # Min/max within day
    agg_dict["sentiment_min"] = pd.NamedAgg(column=sentiment_col, aggfunc="min")
    agg_dict["sentiment_max"] = pd.NamedAgg(column=sentiment_col, aggfunc="max")

    if neg_col:
        agg_dict["sentiment_negative"] = pd.NamedAgg(column=neg_col, aggfunc="mean")
    if neu_col:
        agg_dict["sentiment_neutral"] = pd.NamedAgg(column=neu_col, aggfunc="mean")
    if pos_col:
        agg_dict["sentiment_positive"] = pd.NamedAgg(column=pos_col, aggfunc="mean")

    # Count number of articles per day
    agg_dict["article_count"] = pd.NamedAgg(column=sentiment_col, aggfunc="count")

    daily = df.groupby("Date").agg(**agg_dict)

    # Fill NaN std dev (days with single article)
    daily["sentiment_intraday_std"] = daily["sentiment_intraday_std"].fillna(0)

    # Sentiment range within each day
    daily["sentiment_range"] = daily["sentiment_max"] - daily["sentiment_min"]

    daily.index = pd.to_datetime(daily.index)
    print(f"[PREPROCESS] Daily sentiment: {len(daily)} unique dates, "
          f"avg {daily['article_count'].mean():.1f} articles/day")
    return daily


def merge_stock_sentiment(
    stock_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    save_dir: str = "data/processed",
) -> pd.DataFrame:
    """
    Left-join stock and sentiment data on Date.
    
    Uses LEFT join to preserve all trading days. Missing sentiment
    days are filled with a rolling 5-day average to avoid losing data.

    Parameters
    ----------
    stock_df : pd.DataFrame
        Preprocessed stock data (Date index).
    sentiment_df : pd.DataFrame
        Daily aggregated sentiment (Date index).
    save_dir : str
        Where to save the merged CSV.

    Returns
    -------
    pd.DataFrame
        Merged dataset aligned on trading dates.
    """
    # LEFT join: keep all stock trading days
    merged = stock_df.join(sentiment_df, how="left")

    # Track which days have actual news data
    merged["has_news"] = merged["sentiment_score"].notna().astype(int)
    news_coverage = merged["has_news"].mean() * 100
    print(f"[PREPROCESS] News coverage: {merged['has_news'].sum()}/{len(merged)} "
          f"trading days ({news_coverage:.1f}%)")

    # Fill missing sentiment with rolling 5-day average (forward-looking safe: use shift)
    sentiment_cols = [c for c in merged.columns if "sentiment" in c.lower()]
    for col in sentiment_cols:
        if col == "has_news":
            continue
        # Use rolling mean of available data, then forward-fill any remaining
        rolling_fill = merged[col].rolling(window=5, min_periods=1).mean()
        merged[col] = merged[col].fillna(rolling_fill)
        # Forward fill any remaining NaN at the start
        merged[col] = merged[col].ffill()
        # Backward fill any remaining NaN (edge case)
        merged[col] = merged[col].bfill()

    # Fill missing article_count with 0 (no articles that day)
    if "article_count" in merged.columns:
        merged["article_count"] = merged["article_count"].fillna(0)

    # Drop rows with any NaN in critical price columns
    critical = ["Close", "log_return"]
    available = [c for c in critical if c in merged.columns]
    merged = merged.dropna(subset=available)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "merged_data.csv")
    merged.to_csv(path)
    print(f"[PREPROCESS] Merged data saved -> {path}  ({len(merged)} rows)")
    print(f"[PREPROCESS] Date range: {merged.index.min().date()} to {merged.index.max().date()}")
    return merged


if __name__ == "__main__":
    # Quick test with saved raw data
    stock = pd.read_csv("data/raw/AAPL_stock.csv")
    news = pd.read_csv("data/raw/aapl_news_filtered.csv")

    stock_p = preprocess_stock(stock)
    sentiment_d = aggregate_daily_sentiment(news)
    merged = merge_stock_sentiment(stock_p, sentiment_d)
    print(f"\nFinal merged shape: {merged.shape}")
    print(merged.head())
