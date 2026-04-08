"""
Phase 7: Visualization
- Rolling volatility time series
- Sentiment vs. volatility scatter plot
- Actual vs. predicted volatility per model
- Model comparison bar chart
- Feature importance plot
- Sentiment feature correlation heatmap
- Methodology flowchart
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ─── Style configuration ────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "font.family": "sans-serif",
})

COLORS = {
    "vol5": "#2196F3",
    "vol21": "#FF5722",
    "sentiment": "#4CAF50",
    "actual": "#333333",
    "naive": "#9E9E9E",
    "garch": "#E91E63",
    "linreg_no": "#2196F3",
    "linreg_yes": "#4CAF50",
    "rf_no": "#FF9800",
    "rf_yes": "#8BC34A",
    "gbr_no": "#9C27B0",
    "gbr_yes": "#00BCD4",
}


def plot_rolling_volatility(df: pd.DataFrame, save_dir: str = "outputs"):
    """Plot 5-day and 21-day rolling volatility time series."""
    fig, ax = plt.subplots(figsize=(14, 5))

    if "vol_5d" in df.columns:
        ax.plot(df.index, df["vol_5d"], color=COLORS["vol5"],
                alpha=0.8, linewidth=1, label="5-day Rolling Vol")
    if "vol_21d" in df.columns:
        ax.plot(df.index, df["vol_21d"], color=COLORS["vol21"],
                alpha=0.8, linewidth=1.2, label="21-day Rolling Vol")

    ax.set_title("AAPL Rolling Volatility (Std Dev of Log Returns)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility (σ)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = os.path.join(save_dir, "rolling_volatility.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_sentiment_vs_volatility(df: pd.DataFrame, save_dir: str = "outputs"):
    """Scatter plot: daily sentiment score vs. 5-day rolling volatility."""
    if "sentiment_score" not in df.columns or "vol_5d" not in df.columns:
        print("[VIZ] Skipping sentiment vs volatility — missing columns")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        df["sentiment_score"], df["vol_5d"],
        c=df["vol_5d"], cmap="coolwarm", alpha=0.5, s=15, edgecolors="none"
    )

    # Regression line
    z = np.polyfit(df["sentiment_score"], df["vol_5d"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["sentiment_score"].min(), df["sentiment_score"].max(), 100)
    ax.plot(x_line, p(x_line), color="#E91E63", linewidth=2, label=f"Trend (slope={z[0]:.4f})")

    corr = df["sentiment_score"].corr(df["vol_5d"])
    ax.set_title(f"Sentiment Score vs. 5-Day Volatility  (ρ = {corr:.4f})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Daily Sentiment Score (mean polarity)")
    ax.set_ylabel("5-Day Rolling Volatility")
    ax.legend()
    plt.colorbar(scatter, ax=ax, label="Volatility")
    fig.tight_layout()

    path = os.path.join(save_dir, "sentiment_vs_volatility.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_actual_vs_predicted(
    results: dict,
    save_dir: str = "outputs",
):
    """Plot actual vs. predicted volatility for each model."""
    test_index = results.get("_test_index", None)
    model_names = [k for k in results if not k.startswith("_")]

    fig, axes = plt.subplots(len(model_names), 1, figsize=(14, 3.5 * len(model_names)),
                              sharex=True)
    if len(model_names) == 1:
        axes = [axes]

    color_map = {
        "Naive (Persistence)": COLORS["naive"],
        "GARCH(1,1)": COLORS["garch"],
        "LinReg (No Sentiment)": COLORS["linreg_no"],
        "LinReg (With Sentiment)": COLORS["linreg_yes"],
        "RF (No Sentiment)": COLORS["rf_no"],
        "RF (With Sentiment)": COLORS["rf_yes"],
        "GBR (No Sentiment)": COLORS["gbr_no"],
        "GBR (With Sentiment)": COLORS["gbr_yes"],
    }

    for ax, name in zip(axes, model_names):
        r = results[name]
        actual = r["actuals"]
        pred = r["predictions"]
        color = color_map.get(name, "#666666")

        x = test_index if test_index is not None else range(len(actual))

        ax.plot(x, actual, color=COLORS["actual"], linewidth=1, alpha=0.7, label="Actual")
        ax.plot(x, pred, color=color, linewidth=1, alpha=0.8, label="Predicted", linestyle="--")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_ylabel("Vol")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.suptitle("Actual vs. Predicted Volatility — Model Comparison",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    path = os.path.join(save_dir, "actual_vs_predicted.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_model_comparison_bars(comparison_df: pd.DataFrame, save_dir: str = "outputs"):
    """Bar chart comparing MAE, RMSE, QLIKE, and R² across models."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    axes = axes.flatten()

    n_models = len(comparison_df)
    # Generate a color palette
    palette = sns.color_palette("husl", n_models)

    metrics = ["MAE", "RMSE", "QLIKE", "R²"]
    titles = [
        "Mean Absolute Error (MAE) ↓",
        "Root Mean Squared Error (RMSE) ↓",
        "Quasi-Likelihood (QLIKE) ↓",
        "R-Squared (R²) ↑",
    ]

    for ax, metric, title in zip(axes, metrics, titles):
        if metric not in comparison_df.columns:
            ax.set_visible(False)
            continue
        bars = ax.barh(
            comparison_df["Model"],
            comparison_df[metric],
            color=palette[:n_models],
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(metric)

        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height() / 2.,
                    f" {width:.5f}", va="center", fontsize=8)

    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(save_dir, "model_comparison_bars.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_feature_importance(results: dict, save_dir: str = "outputs"):
    """
    Plot feature importance for models that have it.
    Focuses on the 'With Sentiment' variants to show which features matter.
    """
    importance_models = [
        (name, r["importance"])
        for name, r in results.items()
        if not name.startswith("_") and "importance" in r and "With Sentiment" in name
    ]

    if not importance_models:
        print("[VIZ] No feature importance data available")
        return

    n_models = len(importance_models)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 8))
    if n_models == 1:
        axes = [axes]

    for ax, (name, imp) in zip(axes, importance_models):
        # Top 15 features
        top = imp.head(15).copy()
        top = top.iloc[::-1]  # Reverse for horizontal bar

        # Color sentiment features differently
        colors = []
        for feat in top["Feature"]:
            if any(x in feat.lower() for x in ["sentiment", "article", "has_news", "pn_ratio"]):
                colors.append("#4CAF50")  # Green for sentiment
            elif "garch" in feat.lower():
                colors.append("#E91E63")  # Pink for GARCH
            else:
                colors.append("#2196F3")  # Blue for volatility

        ax.barh(top["Feature"], top["Importance"], color=colors, edgecolor="white")
        ax.set_title(f"Feature Importance: {name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance")

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#2196F3", label="Volatility features"),
            Patch(facecolor="#4CAF50", label="Sentiment features"),
            Patch(facecolor="#E91E63", label="GARCH features"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    fig.suptitle("Feature Importance Analysis — Which Features Matter?",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(save_dir, "feature_importance.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_sentiment_correlation_heatmap(df: pd.DataFrame, save_dir: str = "outputs"):
    """Correlation heatmap of sentiment features vs volatility."""
    # Select relevant columns
    vol_cols = [c for c in df.columns if "vol_" in c and "target" not in c and "lag" not in c]
    sent_cols = [c for c in df.columns if any(x in c for x in ["sentiment", "article", "has_news"])
                 and "target" not in c]
    target_cols = [c for c in df.columns if "target" in c]

    all_cols = vol_cols[:3] + sent_cols[:12] + target_cols[:2]
    available = [c for c in all_cols if c in df.columns]

    if len(available) < 3:
        print("[VIZ] Not enough columns for correlation heatmap")
        return

    corr_matrix = df[available].corr()

    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, ax=ax,
        annot_kws={"fontsize": 8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(save_dir, "correlation_heatmap.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_methodology_flowchart(save_dir: str = "outputs"):
    """
    Create a methodology flowchart using matplotlib.
    Flow: Data -> Preprocessing -> Sentiment -> Features -> Model -> Evaluation
    """
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 4)
    ax.axis("off")

    steps = [
        ("Stock Data\n(yfinance)\n2021-2024", "#2196F3"),
        ("News Data\n(Kaggle)\n29K articles", "#FF9800"),
        ("Preprocess\n(Left Join,\nFill Gaps)", "#9C27B0"),
        ("Feature\nEngineering\n(25+ features)", "#00BCD4"),
        ("Modeling\n(8 models:\nRF, GBR, etc)", "#E91E63"),
        ("Evaluation\n(MAE, RMSE,\nR², DM test)", "#FF5722"),
    ]

    box_w, box_h = 2.1, 2.4
    gap = 0.4
    y_center = 2.0

    for i, (label, color) in enumerate(steps):
        x = 0.5 + i * (box_w + gap)
        y = y_center - box_h / 2

        # Rounded rectangle
        rect = mpatches.FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.15",
            facecolor=color, edgecolor="white", linewidth=2, alpha=0.85
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, y_center, label,
                ha="center", va="center", fontsize=8.5,
                color="white", fontweight="bold", linespacing=1.4)

        # Arrow to next box
        if i < len(steps) - 1:
            ax.annotate(
                "", xy=(x + box_w + gap * 0.15, y_center),
                xytext=(x + box_w + 0.02, y_center),
                arrowprops=dict(arrowstyle="->", color="#555", lw=2)
            )

    ax.set_title("Methodology Pipeline", fontsize=14, fontweight="bold", pad=15)
    fig.tight_layout()

    path = os.path.join(save_dir, "methodology_flowchart.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_sentiment_timeseries(df: pd.DataFrame, save_dir: str = "outputs"):
    """Plot sentiment score and stock price over time (dual axis)."""
    if "sentiment_score" not in df.columns:
        return

    fig, ax1 = plt.subplots(figsize=(14, 5))

    ax1.plot(df.index, df["Close"], color="#2196F3", linewidth=1, alpha=0.8)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("AAPL Close Price ($)", color="#2196F3")
    ax1.tick_params(axis="y", labelcolor="#2196F3")

    ax2 = ax1.twinx()
    ax2.plot(df.index, df["sentiment_score"].rolling(21).mean(),
             color="#4CAF50", linewidth=1, alpha=0.7)
    ax2.set_ylabel("21-Day Avg Sentiment Score", color="#4CAF50")
    ax2.tick_params(axis="y", labelcolor="#4CAF50")

    ax1.set_title("AAPL Price & Sentiment Over Time", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.2)
    fig.tight_layout()

    path = os.path.join(save_dir, "sentiment_timeseries.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def plot_sentiment_improvement_comparison(comparison_df: pd.DataFrame, save_dir: str = "outputs"):
    """Bar chart showing sentiment improvement across model types."""
    # Find pairs
    model_types = []
    for _, row in comparison_df.iterrows():
        name = row["Model"]
        if "No Sentiment" in name:
            base = name.split(" (")[0]
            with_name = f"{base} (With Sentiment)"
            with_row = comparison_df[comparison_df["Model"] == with_name]
            if len(with_row) > 0:
                rmse_no = row["RMSE"]
                rmse_yes = with_row["RMSE"].values[0]
                pct = ((rmse_no - rmse_yes) / rmse_no) * 100
                model_types.append({"Model": base, "Improvement (%)": pct})

    if not model_types:
        return

    imp_df = pd.DataFrame(model_types)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4CAF50" if v > 0 else "#F44336" for v in imp_df["Improvement (%)"]]
    bars = ax.bar(imp_df["Model"], imp_df["Improvement (%)"], color=colors, edgecolor="white")

    for bar, val in zip(bars, imp_df["Improvement (%)"]):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                f"{val:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("RMSE Improvement from Adding Sentiment Features",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("RMSE Improvement (%)")
    ax.axhline(y=0, color="#333", linewidth=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(save_dir, "sentiment_improvement.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {path}")


def generate_all_plots(
    features_df: pd.DataFrame,
    model_results: dict,
    comparison_df: pd.DataFrame,
    save_dir: str = "outputs",
):
    """Generate all visualization outputs."""
    os.makedirs(save_dir, exist_ok=True)
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    plot_rolling_volatility(features_df, save_dir)
    plot_sentiment_vs_volatility(features_df, save_dir)
    plot_sentiment_timeseries(features_df, save_dir)
    plot_sentiment_correlation_heatmap(features_df, save_dir)
    plot_actual_vs_predicted(model_results, save_dir)
    plot_model_comparison_bars(comparison_df, save_dir)
    plot_sentiment_improvement_comparison(comparison_df, save_dir)
    plot_feature_importance(model_results, save_dir)
    plot_methodology_flowchart(save_dir)

    print("=" * 60)
    print("ALL VISUALIZATIONS COMPLETE")
    print("=" * 60 + "\n")
