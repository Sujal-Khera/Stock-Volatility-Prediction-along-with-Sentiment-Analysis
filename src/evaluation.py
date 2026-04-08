"""
Phase 6: Evaluation
- Metrics: MAE, RMSE, QLIKE, R²
- Model comparison table
- Sentiment improvement analysis
- Diebold-Mariano test for statistical significance
- Export results
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mae(actual, predicted):
    """Mean Absolute Error."""
    return mean_absolute_error(actual, predicted)


def rmse(actual, predicted):
    """Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(actual, predicted))


def r_squared(actual, predicted):
    """R-squared (coefficient of determination)."""
    return r2_score(actual, predicted)


def qlike(actual, predicted):
    """
    QLIKE (Quasi-Likelihood) loss function.

    QLIKE = mean( actual/predicted - log(actual/predicted) - 1 )

    Common in volatility forecasting literature.
    Lower is better.
    """
    # Avoid division by zero
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    # Ensure positivity
    eps = 1e-10
    actual = np.maximum(actual, eps)
    predicted = np.maximum(predicted, eps)

    # Convert to variance (sq) for QLIKE
    actual_var = actual ** 2
    predicted_var = predicted ** 2

    ql = actual_var / predicted_var - np.log(actual_var / predicted_var) - 1
    return np.mean(ql)


def diebold_mariano_test(actual, pred1, pred2, h=1):
    """
    Diebold-Mariano test for comparing forecast accuracy.
    
    Tests whether two forecasts have equal predictive accuracy.
    
    Parameters
    ----------
    actual : array-like
        Actual values.
    pred1, pred2 : array-like
        Predictions from model 1 and model 2.
    h : int
        Forecast horizon.
    
    Returns
    -------
    dict with 'statistic' and 'p_value'.
    Negative statistic: pred2 is better. Positive: pred1 is better.
    """
    from scipy import stats
    
    actual = np.array(actual)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)
    
    # Loss differential (squared errors)
    e1 = (actual - pred1) ** 2
    e2 = (actual - pred2) ** 2
    d = e1 - e2  # Positive means model 2 is better
    
    n = len(d)
    d_mean = np.mean(d)
    
    # Autocovariance-robust variance (Newey-West style)
    gamma_0 = np.var(d, ddof=0)
    gamma_sum = 0
    for k in range(1, h):
        gamma_k = np.cov(d[:-k], d[k:])[0, 1] if k < n else 0
        gamma_sum += 2 * gamma_k
    
    var_d = (gamma_0 + gamma_sum) / n
    
    if var_d <= 0:
        return {"statistic": 0.0, "p_value": 1.0}
    
    dm_stat = d_mean / np.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    
    return {"statistic": dm_stat, "p_value": p_value}


def evaluate_models(
    results: dict,
    save_dir: str = "outputs",
) -> pd.DataFrame:
    """
    Evaluate all models and produce a comparison table.

    Parameters
    ----------
    results : dict
        Output from modeling.run_all_models().
    save_dir : str
        Where to save outputs.

    Returns
    -------
    pd.DataFrame
        Model comparison table with MAE, RMSE, QLIKE, R².
    """
    rows = []
    for name, r in results.items():
        if name.startswith("_"):
            continue

        actual = r["actuals"]
        predicted = r["predictions"]

        row = {
            "Model": name,
            "MAE": mae(actual, predicted),
            "RMSE": rmse(actual, predicted),
            "QLIKE": qlike(actual, predicted),
            "R²": r_squared(actual, predicted),
        }
        rows.append(row)
        print(f"[EVAL] {name:30s}  MAE={row['MAE']:.6f}  RMSE={row['RMSE']:.6f}  "
              f"QLIKE={row['QLIKE']:.6f}  R²={row['R²']:.4f}")

    comparison = pd.DataFrame(rows)
    comparison = comparison.sort_values("RMSE").reset_index(drop=True)

    # ─── Sentiment improvement analysis ─────────────────────────────
    print("\n" + "─" * 60)
    print("SENTIMENT IMPROVEMENT ANALYSIS")
    print("─" * 60)
    
    model_pairs = [
        ("LinReg (No Sentiment)", "LinReg (With Sentiment)"),
        ("RF (No Sentiment)", "RF (With Sentiment)"),
        ("GBR (No Sentiment)", "GBR (With Sentiment)"),
    ]
    
    improvement_rows = []
    for no_sent_name, with_sent_name in model_pairs:
        if no_sent_name in results and with_sent_name in results:
            no_sent = results[no_sent_name]
            with_sent = results[with_sent_name]
            
            rmse_no = rmse(no_sent["actuals"], no_sent["predictions"])
            rmse_yes = rmse(with_sent["actuals"], with_sent["predictions"])
            rmse_diff = rmse_no - rmse_yes
            pct_improvement = (rmse_diff / rmse_no) * 100
            
            mae_no = mae(no_sent["actuals"], no_sent["predictions"])
            mae_yes = mae(with_sent["actuals"], with_sent["predictions"])
            mae_pct = ((mae_no - mae_yes) / mae_no) * 100
            
            # Diebold-Mariano test
            dm_result = diebold_mariano_test(
                no_sent["actuals"], no_sent["predictions"], with_sent["predictions"]
            )
            
            print(f"\n  {no_sent_name} vs {with_sent_name}:")
            print(f"    RMSE improvement: {rmse_diff:+.6f} ({pct_improvement:+.2f}%)")
            print(f"    MAE  improvement: {mae_no - mae_yes:+.6f} ({mae_pct:+.2f}%)")
            print(f"    DM test: statistic={dm_result['statistic']:.4f}, "
                  f"p-value={dm_result['p_value']:.4f}")
            sig = "YES ✓" if dm_result["p_value"] < 0.05 else "NO"
            print(f"    Significant at 5%: {sig}")
            
            improvement_rows.append({
                "Model Type": no_sent_name.split(" (")[0],
                "RMSE No Sent": rmse_no,
                "RMSE With Sent": rmse_yes,
                "RMSE Improvement (%)": pct_improvement,
                "MAE Improvement (%)": mae_pct,
                "DM p-value": dm_result["p_value"],
                "Significant": dm_result["p_value"] < 0.05,
            })
    
    if improvement_rows:
        imp_df = pd.DataFrame(improvement_rows)
        imp_path = os.path.join(save_dir, "sentiment_improvement.csv")
        imp_df.to_csv(imp_path, index=False)
        print(f"\n[EVAL] Sentiment improvement table saved -> {imp_path}")

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "model_comparison.csv")
    comparison.to_csv(path, index=False)
    print(f"\n[EVAL] Comparison table saved -> {path}")
    return comparison


if __name__ == "__main__":
    # Quick standalone test
    actual = np.random.rand(100) * 0.02
    pred = actual + np.random.randn(100) * 0.002
    print(f"MAE  = {mae(actual, pred):.6f}")
    print(f"RMSE = {rmse(actual, pred):.6f}")
    print(f"R²   = {r_squared(actual, pred):.6f}")
    print(f"QLIKE= {qlike(actual, pred):.6f}")
