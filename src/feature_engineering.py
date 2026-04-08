"""
Phase 4: Feature Engineering
- Rolling volatility (5-day and 21-day std dev of log returns)
- Lag features (volatility at t-1, t-5)
- Rolling sentiment features (3d, 5d, 10d moving averages)
- Sentiment volatility and momentum
- Interaction features (sentiment × volatility)
- GARCH conditional volatility as a feature
- Target: next-day rolling volatility (vol_t+1)
"""

import os
import warnings
import numpy as np
import pandas as pd
from arch import arch_model


def _compute_garch_feature(log_returns: pd.Series) -> pd.Series:
    """
    Fit GARCH(1,1) on entire training data and extract conditional volatility.
    This is used as a FEATURE, not as a standalone predictor.
    
    Parameters
    ----------
    log_returns : pd.Series
        Log return series.
    
    Returns
    -------
    pd.Series
        Conditional volatility from GARCH(1,1).
    """
    returns_pct = log_returns.values * 100  # Scale for numerical stability
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = arch_model(returns_pct, vol="Garch", p=1, q=1, mean="Constant", dist="Normal")
        result = model.fit(disp="off", show_warning=False)
    
    # Conditional volatility (rescale back from percentage)
    cond_vol = result.conditional_volatility / 100
    
    return pd.Series(cond_vol, index=log_returns.index, name="garch_vol")


def engineer_features(
    df: pd.DataFrame,
    windows: list = [5, 21],
    save_dir: str = "data/processed",
) -> pd.DataFrame:
    """
    Create volatility, sentiment, and interaction features from merged stock+sentiment data.

    Features created:
        Volatility:
        - vol_5d, vol_21d       : Rolling std dev of log returns
        - vol_5d_lag1/lag5      : Lagged volatility
        - vol_21d_lag1          : Lagged 21-day vol
        - garch_vol             : GARCH(1,1) conditional volatility (as feature)
        
        Sentiment (rolling):
        - sentiment_3d/5d/10d   : Rolling averages of sentiment
        - sentiment_vol_5d      : Rolling std dev of sentiment (sentiment instability)
        - sentiment_momentum    : 1-day change in sentiment
        - sentiment_momentum_3d : 3-day change in sentiment
        - abs_sentiment_dev     : Absolute deviation from neutral (0.5)
        
        Interaction:
        - sentiment_x_vol       : sentiment_score × vol_5d_lag1
        - neg_sentiment_x_vol   : sentiment_negative × vol_5d_lag1
        
        Target:
        - target_vol_5d         : Next-day 5-day rolling vol

    Parameters
    ----------
    df : pd.DataFrame
        Merged stock+sentiment data with 'log_return' column.
    windows : list of int
        Rolling window sizes for volatility calculation.
    save_dir : str
        Where to save the feature-engineered CSV.

    Returns
    -------
    pd.DataFrame
        Data with all features and targets; NaN rows dropped.
    """
    data = df.copy()

    # ─── Volatility features ────────────────────────────────────────
    for w in windows:
        col = f"vol_{w}d"
        # Rolling standard deviation of log returns
        data[col] = data["log_return"].rolling(window=w).std()

        # Lag features
        data[f"{col}_lag1"] = data[col].shift(1)
        data[f"{col}_lag5"] = data[col].shift(5)

        # Target: next-day volatility (shift -1 means tomorrow's value)
        data[f"target_{col}"] = data[col].shift(-1)

    # Additional lag: 21-day vol lag1 as feature for 5d target
    if "vol_21d" in data.columns:
        data["vol_21d_lag1"] = data["vol_21d"].shift(1)

    # ─── GARCH conditional volatility as feature ────────────────────
    print("[FEATURES] Computing GARCH(1,1) conditional volatility feature ...")
    try:
        garch_vol = _compute_garch_feature(data["log_return"])
        data["garch_vol"] = garch_vol.values
        data["garch_vol_lag1"] = data["garch_vol"].shift(1)
        print("[FEATURES] GARCH feature computed successfully.")
    except Exception as e:
        print(f"[FEATURES] Warning: GARCH feature failed ({e}), skipping.")
        data["garch_vol"] = np.nan
        data["garch_vol_lag1"] = np.nan

    # ─── Sentiment features ─────────────────────────────────────────
    if "sentiment_score" in data.columns:
        # Rolling sentiment averages (capture sentiment trends)
        for w in [3, 5, 10]:
            data[f"sentiment_{w}d"] = data["sentiment_score"].rolling(window=w).mean()

        # Sentiment volatility (instability/disagreement over time)
        data["sentiment_vol_5d"] = data["sentiment_score"].rolling(window=5).std()

        # Sentiment momentum (direction of sentiment change)
        data["sentiment_momentum"] = data["sentiment_score"].diff(1)
        data["sentiment_momentum_3d"] = data["sentiment_score"].diff(3)

        # Absolute deviation from neutral (0.5) — captures extreme sentiment
        data["abs_sentiment_dev"] = (data["sentiment_score"] - 0.5).abs()

        # Sentiment skew: positive vs negative component ratio
        if "sentiment_positive" in data.columns and "sentiment_negative" in data.columns:
            data["sentiment_pn_ratio"] = (
                data["sentiment_positive"] / (data["sentiment_negative"] + 1e-6)
            )

    # ─── Interaction features ───────────────────────────────────────
    if "sentiment_score" in data.columns and "vol_5d_lag1" in data.columns:
        data["sentiment_x_vol"] = data["sentiment_score"] * data["vol_5d_lag1"]

    if "sentiment_negative" in data.columns and "vol_5d_lag1" in data.columns:
        data["neg_sentiment_x_vol"] = data["sentiment_negative"] * data["vol_5d_lag1"]

    # Intraday sentiment features (if available from preprocessing)
    if "sentiment_intraday_std" in data.columns:
        data["sentiment_intraday_std_lag1"] = data["sentiment_intraday_std"].shift(1)
    if "sentiment_range" in data.columns:
        data["sentiment_range_lag1"] = data["sentiment_range"].shift(1)

    # Article count log transform (reduces skew)
    if "article_count" in data.columns:
        data["log_article_count"] = np.log1p(data["article_count"])

    # ─── Drop NaN rows ──────────────────────────────────────────────
    n_before = len(data)
    data = data.dropna()
    n_after = len(data)
    print(f"[FEATURES] Dropped {n_before - n_after} NaN rows -> {n_after} rows remain")

    # Print feature summary
    feature_cols = [c for c in data.columns if any(
        x in c for x in ["vol_", "sentiment", "garch", "article", "has_news"]
    ) and "target" not in c]
    print(f"[FEATURES] Total feature columns: {len(feature_cols)}")
    print(f"[FEATURES] Feature columns: {feature_cols}")

    # Print correlations with target
    target = "target_vol_5d"
    if target in data.columns:
        print(f"\n[FEATURES] Correlations with {target}:")
        corrs = {}
        for col in feature_cols:
            if col in data.columns:
                c = data[col].corr(data[target])
                corrs[col] = c
        # Sort by absolute correlation
        for col, c in sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True):
            marker = " ***" if abs(c) > 0.1 else ""
            print(f"  {col:35s}: {c:+.4f}{marker}")

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "features.csv")
    data.to_csv(path)
    print(f"\n[FEATURES] Saved -> {path}")
    return data


if __name__ == "__main__":
    merged = pd.read_csv("data/processed/merged_data.csv", index_col=0, parse_dates=True)
    features = engineer_features(merged)
    print(f"\nFeature data shape: {features.shape}")
    print(features.describe())
