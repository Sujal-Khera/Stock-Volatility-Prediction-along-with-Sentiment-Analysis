"""
Phase 5: Modeling
- Naive Baseline: vol_t+1 = vol_t (persistence)
- GARCH(1,1): conditional volatility from arch library
- Linear Regression without/with sentiment
- Random Forest without/with sentiment
- Gradient Boosting (XGBoost-style) without/with sentiment
- Feature importance analysis
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from arch import arch_model

warnings.filterwarnings("ignore", category=FutureWarning)


def train_test_split_chronological(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple:
    """
    Chronological train/test split (no shuffling).

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered data (DatetimeIndex, sorted).
    train_ratio : float
        Fraction of data for training.

    Returns
    -------
    tuple of (train_df, test_df)
    """
    n = len(df)
    split_idx = int(n * train_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    print(f"[MODEL] Train: {len(train)} rows ({train.index[0].date()} -> {train.index[-1].date()})")
    print(f"[MODEL] Test : {len(test)} rows ({test.index[0].date()} -> {test.index[-1].date()})")
    return train, test


def naive_model(train: pd.DataFrame, test: pd.DataFrame, target: str = "target_vol_5d"):
    """
    Naive persistence model: prediction = current day's volatility.
    vol_t+1 = vol_t
    """
    vol_col = target.replace("target_", "")  # e.g., 'vol_5d'
    predictions = test[vol_col].values
    actuals = test[target].values
    print(f"[MODEL] Naive model fitted (persistence: {vol_col})")
    return actuals, predictions


def garch_model(train: pd.DataFrame, test: pd.DataFrame, target: str = "target_vol_5d"):
    """
    GARCH(1,1) model fitted on training log returns.
    Produces conditional volatility forecasts for the test period.
    """
    # Scale returns to percentage for numerical stability
    returns_train = train["log_return"].values * 100
    returns_all = pd.concat([train, test])["log_return"].values * 100

    print("[MODEL] Fitting GARCH(1,1) ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = arch_model(returns_train, vol="Garch", p=1, q=1, mean="Constant", dist="Normal")
        result = model.fit(disp="off")

    print(f"[MODEL] GARCH params: omega={result.params.get('omega', 'N/A'):.6f}, "
          f"alpha={result.params.get('alpha[1]', 'N/A'):.6f}, "
          f"beta={result.params.get('beta[1]', 'N/A'):.6f}")

    # Rolling one-step-ahead forecasts on test set
    n_train = len(train)
    n_test = len(test)

    # Refit on expanding window for out-of-sample forecasts
    cond_vol_predictions = []
    for i in range(n_test):
        window = returns_all[:n_train + i]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = arch_model(window, vol="Garch", p=1, q=1, mean="Constant", dist="Normal")
            r = m.fit(disp="off", show_warning=False)
            forecast = r.forecast(horizon=1)
            # Convert variance forecast back to std dev and rescale from percentage
            pred_vol = np.sqrt(forecast.variance.values[-1, 0]) / 100
            cond_vol_predictions.append(pred_vol)

    predictions = np.array(cond_vol_predictions)
    actuals = test[target].values
    print(f"[MODEL] GARCH forecasts complete. {len(predictions)} predictions")
    return actuals, predictions


def _get_base_features(features_df, target):
    """Get base volatility feature columns (no sentiment)."""
    vol_col = target.replace("target_", "")
    base_features = [f"{vol_col}_lag1", f"{vol_col}_lag5"]
    
    # Add 21-day vol lag if available
    if "vol_21d_lag1" in features_df.columns:
        base_features.append("vol_21d_lag1")
    
    # Add GARCH conditional vol if available
    if "garch_vol_lag1" in features_df.columns:
        base_features.append("garch_vol_lag1")
    
    return [f for f in base_features if f in features_df.columns]


def _get_sentiment_features(features_df):
    """Get all sentiment-related feature columns."""
    sentiment_features = []
    
    # Core sentiment
    for col in ["sentiment_score", "sentiment_negative", "sentiment_positive"]:
        if col in features_df.columns:
            sentiment_features.append(col)
    
    # Rolling sentiment
    for col in ["sentiment_3d", "sentiment_5d", "sentiment_10d"]:
        if col in features_df.columns:
            sentiment_features.append(col)
    
    # Sentiment dynamics
    for col in ["sentiment_vol_5d", "sentiment_momentum", "sentiment_momentum_3d",
                "abs_sentiment_dev", "sentiment_pn_ratio"]:
        if col in features_df.columns:
            sentiment_features.append(col)
    
    # Interaction terms
    for col in ["sentiment_x_vol", "neg_sentiment_x_vol"]:
        if col in features_df.columns:
            sentiment_features.append(col)
    
    # Intraday sentiment stats
    for col in ["sentiment_intraday_std", "sentiment_intraday_std_lag1",
                "sentiment_range", "sentiment_range_lag1"]:
        if col in features_df.columns:
            sentiment_features.append(col)
    
    # Article count
    for col in ["article_count", "log_article_count", "has_news"]:
        if col in features_df.columns:
            sentiment_features.append(col)
    
    return sentiment_features


def linear_regression_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list,
    target: str = "target_vol_5d",
    model_name: str = "LinReg",
):
    """
    Linear regression with specified features.

    Parameters
    ----------
    train, test : pd.DataFrame
    feature_cols : list of str
        Column names to use as features.
    target : str
        Target column.
    model_name : str
        Display name for logging.

    Returns
    -------
    tuple of (actuals, predictions, model, scaler, feature_importance)
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].values)
    X_test = scaler.transform(test[feature_cols].values)
    y_train = train[target].values
    y_test = test[target].values

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Ensure non-negative predictions (volatility can't be negative)
    predictions = np.maximum(predictions, 0)

    # Feature importance (absolute standardized coefficients)
    importance = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": np.abs(model.coef_),
        "Coefficient": model.coef_,
    }).sort_values("Importance", ascending=False)

    print(f"\n[MODEL] {model_name} — {len(feature_cols)} features")
    print(f"[MODEL] R² (train) = {model.score(X_train, y_train):.4f}")
    print(f"[MODEL] Top features:")
    for _, row in importance.head(5).iterrows():
        print(f"  {row['Feature']:35s}  coef={row['Coefficient']:+.6f}")

    return y_test, predictions, model, scaler, importance


def random_forest_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list,
    target: str = "target_vol_5d",
    model_name: str = "RF",
):
    """
    Random Forest regressor with specified features.
    
    Returns
    -------
    tuple of (actuals, predictions, model, feature_importance)
    """
    X_train = train[feature_cols].values
    X_test = test[feature_cols].values
    y_train = train[target].values
    y_test = test[target].values

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Feature importance
    importance = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)

    print(f"\n[MODEL] {model_name} — {len(feature_cols)} features, 200 trees")
    print(f"[MODEL] R² (train) = {r2_train:.4f}, R² (test) = {r2_test:.4f}")
    print(f"[MODEL] Top features:")
    for _, row in importance.head(5).iterrows():
        print(f"  {row['Feature']:35s}  importance={row['Importance']:.4f}")

    return y_test, predictions, model, importance


def gradient_boosting_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list,
    target: str = "target_vol_5d",
    model_name: str = "GBR",
):
    """
    Gradient Boosting regressor with specified features.
    
    Returns
    -------
    tuple of (actuals, predictions, model, feature_importance)
    """
    X_train = train[feature_cols].values
    X_test = test[feature_cols].values
    y_train = train[target].values
    y_test = test[target].values

    model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Feature importance
    importance = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)

    print(f"\n[MODEL] {model_name} — {len(feature_cols)} features, 300 trees")
    print(f"[MODEL] R² (train) = {r2_train:.4f}, R² (test) = {r2_test:.4f}")
    print(f"[MODEL] Top features:")
    for _, row in importance.head(5).iterrows():
        print(f"  {row['Feature']:35s}  importance={row['Importance']:.4f}")

    return y_test, predictions, model, importance


def run_all_models(
    features_df: pd.DataFrame,
    target: str = "target_vol_5d",
    train_ratio: float = 0.8,
) -> dict:
    """
    Run all models and return results.

    Returns
    -------
    dict
        Keys: model names. Values: dict with 'actuals', 'predictions', and optionally 'importance'.
    """
    train, test = train_test_split_chronological(features_df, train_ratio)

    results = {}
    base_features = _get_base_features(features_df, target)
    sentiment_features = _get_sentiment_features(features_df)
    all_features = base_features + sentiment_features

    print(f"\n[MODEL] Base features ({len(base_features)}): {base_features}")
    print(f"[MODEL] Sentiment features ({len(sentiment_features)}): {sentiment_features}")
    print(f"[MODEL] Total features: {len(all_features)}")

    # 1) Naive baseline
    print("\n" + "─" * 40)
    act, pred = naive_model(train, test, target)
    results["Naive (Persistence)"] = {"actuals": act, "predictions": pred}

    # 2) GARCH(1,1) standalone
    print("\n" + "─" * 40)
    act, pred = garch_model(train, test, target)
    results["GARCH(1,1)"] = {"actuals": act, "predictions": pred}

    # 3) Linear Regression WITHOUT sentiment
    print("\n" + "─" * 40)
    act, pred, _, _, imp = linear_regression_model(
        train, test, base_features, target, "LinReg (No Sentiment)"
    )
    results["LinReg (No Sentiment)"] = {"actuals": act, "predictions": pred, "importance": imp}

    # 4) Linear Regression WITH sentiment
    print("\n" + "─" * 40)
    act, pred, _, _, imp = linear_regression_model(
        train, test, all_features, target, "LinReg (With Sentiment)"
    )
    results["LinReg (With Sentiment)"] = {"actuals": act, "predictions": pred, "importance": imp}

    # 5) Random Forest WITHOUT sentiment
    print("\n" + "─" * 40)
    act, pred, _, imp = random_forest_model(
        train, test, base_features, target, "RF (No Sentiment)"
    )
    results["RF (No Sentiment)"] = {"actuals": act, "predictions": pred, "importance": imp}

    # 6) Random Forest WITH sentiment
    print("\n" + "─" * 40)
    act, pred, _, imp = random_forest_model(
        train, test, all_features, target, "RF (With Sentiment)"
    )
    results["RF (With Sentiment)"] = {"actuals": act, "predictions": pred, "importance": imp}

    # 7) Gradient Boosting WITHOUT sentiment
    print("\n" + "─" * 40)
    act, pred, _, imp = gradient_boosting_model(
        train, test, base_features, target, "GBR (No Sentiment)"
    )
    results["GBR (No Sentiment)"] = {"actuals": act, "predictions": pred, "importance": imp}

    # 8) Gradient Boosting WITH sentiment
    print("\n" + "─" * 40)
    act, pred, _, imp = gradient_boosting_model(
        train, test, all_features, target, "GBR (With Sentiment)"
    )
    results["GBR (With Sentiment)"] = {"actuals": act, "predictions": pred, "importance": imp}

    # Store test index for plotting
    results["_test_index"] = test.index
    # Store feature lists for reference
    results["_base_features"] = base_features
    results["_sentiment_features"] = sentiment_features

    return results


if __name__ == "__main__":
    features = pd.read_csv(
        "data/processed/features.csv", index_col=0, parse_dates=True
    )
    results = run_all_models(features)
    for name, r in results.items():
        if name.startswith("_"):
            continue
        print(f"\n{name}: {len(r['predictions'])} predictions")
