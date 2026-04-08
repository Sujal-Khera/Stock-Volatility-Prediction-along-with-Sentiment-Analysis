"""
Sentiment-Augmented Stock Volatility Prediction
================================================
End-to-end pipeline runner.

Phases:
    1. Data Collection (yfinance + Kaggle news — aligned 2021-2024)
    2. Preprocessing (left join, rolling fill, log returns, sentiment aggregation)
    3. Feature Engineering (rolling vol, sentiment dynamics, GARCH, interactions)
    4. Modeling (Naive, GARCH, LinReg, Random Forest, Gradient Boosting ± sentiment)
    5. Evaluation (MAE, RMSE, QLIKE, R², Diebold-Mariano test)
    6. Visualization (all plots → outputs/)
"""

import sys
import os
import time
import warnings

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_collection import download_stock_data, download_news_data
from src.preprocessing import preprocess_stock, aggregate_daily_sentiment, merge_stock_sentiment
from src.feature_engineering import engineer_features
from src.modeling import run_all_models
from src.evaluation import evaluate_models
from src.visualization import generate_all_plots


def main():
    """Run the complete pipeline."""
    t0 = time.time()
    print("=" * 70)
    print("  SENTIMENT-AUGMENTED STOCK VOLATILITY PREDICTION")
    print("  Pipeline Start (v2 — Improved)")
    print("=" * 70)

    # ─── Phase 1: Data Collection ────────────────────────────────────
    print("\n" + "─" * 50)
    print("PHASE 1: DATA COLLECTION")
    print("─" * 50)

    stock_df = download_stock_data(
        ticker="AAPL",
        start="2021-01-01",
        end="2024-11-28",
        save_dir="data/raw",
    )

    news_df = download_news_data(
        save_dir="data/raw",
        filter_from="2021-01-01",
    )

    # ─── Phase 2: Preprocessing ─────────────────────────────────────
    print("\n" + "─" * 50)
    print("PHASE 2: PREPROCESSING")
    print("─" * 50)

    stock_processed = preprocess_stock(stock_df)
    sentiment_daily = aggregate_daily_sentiment(news_df)
    merged = merge_stock_sentiment(stock_processed, sentiment_daily)

    print(f"\nMerged data preview:")
    preview_cols = ["Close", "log_return", "sentiment_score", "article_count", "has_news"]
    available_cols = [c for c in preview_cols if c in merged.columns]
    print(merged[available_cols].describe())

    # ─── Phase 3: Feature Engineering ───────────────────────────────
    print("\n" + "─" * 50)
    print("PHASE 3: FEATURE ENGINEERING")
    print("─" * 50)

    features = engineer_features(merged, windows=[5, 21])

    # ─── Phase 4: Modeling ──────────────────────────────────────────
    print("\n" + "─" * 50)
    print("PHASE 4: MODELING")
    print("─" * 50)

    results = run_all_models(features, target="target_vol_5d", train_ratio=0.8)

    # ─── Phase 5: Evaluation ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("PHASE 5: EVALUATION")
    print("─" * 50)

    comparison = evaluate_models(results, save_dir="outputs")
    print("\nModel Comparison Table:")
    print(comparison.to_string(index=False))

    # ─── Phase 6: Visualization ─────────────────────────────────────
    print("\n" + "─" * 50)
    print("PHASE 6: VISUALIZATION")
    print("─" * 50)

    generate_all_plots(features, results, comparison, save_dir="outputs")

    # ─── Summary ────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print(f"  PIPELINE COMPLETE — {elapsed:.1f}s elapsed")
    print("=" * 70)

    # Print key findings
    best = comparison.iloc[0]
    worst = comparison.iloc[-1]
    print(f"\n  Best model  : {best['Model']}  (RMSE={best['RMSE']:.6f}, R²={best['R²']:.4f})")
    print(f"  Worst model : {worst['Model']}  (RMSE={worst['RMSE']:.6f}, R²={worst['R²']:.4f})")

    # Sentiment impact for each model type
    print("\n  SENTIMENT IMPACT SUMMARY:")
    print("  " + "-" * 55)
    model_types = ["LinReg", "RF", "GBR"]
    for mtype in model_types:
        no_sent = comparison[comparison["Model"].str.contains(f"{mtype}.*No Sentiment", regex=True)]
        yes_sent = comparison[comparison["Model"].str.contains(f"{mtype}.*With Sentiment", regex=True)]
        if len(no_sent) > 0 and len(yes_sent) > 0:
            rmse_diff = no_sent["RMSE"].values[0] - yes_sent["RMSE"].values[0]
            pct_change = (rmse_diff / no_sent["RMSE"].values[0]) * 100
            direction = "IMPROVES" if rmse_diff > 0 else "WORSENS"
            print(f"  {mtype:8s}: Sentiment {direction} RMSE by {abs(pct_change):.2f}%")

    print(f"\n  Outputs saved to: outputs/")
    print("  " + "-" * 40)
    for f in sorted(os.listdir("outputs")):
        print(f"    • {f}")


if __name__ == "__main__":
    main()