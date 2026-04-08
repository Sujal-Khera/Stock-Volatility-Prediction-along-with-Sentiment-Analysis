# Sentiment-Augmented Stock Volatility Prediction

## Overview
This project analyzes the relationship between news sentiment and AAPL stock volatility, comparing multiple forecasting models with and without sentiment augmentation.

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py

# Or run as Jupyter notebook
jupyter notebook notebooks/pipeline.ipynb
```

## Project Structure
```
predictive/
├── data/
│   ├── raw/                  # Raw stock & news CSVs
│   └── processed/            # Cleaned, merged, feature-engineered data
├── src/
│   ├── data_collection.py    # yfinance + Kaggle data download
│   ├── preprocessing.py      # Forward fill, log returns, alignment
│   ├── feature_engineering.py # Rolling vol, lags, target
│   ├── modeling.py           # Naive, GARCH, LinReg (±sentiment)
│   ├── evaluation.py         # MAE, RMSE, QLIKE metrics
│   └── visualization.py      # All plots
├── notebooks/
│   └── pipeline.ipynb        # Jupyter notebook version
├── outputs/                  # Generated plots & tables
├── main.py                   # End-to-end pipeline
├── progress_log.md           # Detailed progress & reasoning
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Pipeline Phases
1. **Data Collection** — AAPL stock data (yfinance) + financial news (Kaggle)
2. **Preprocessing** — Forward fill, log returns, daily sentiment aggregation
3. **Feature Engineering** — Rolling volatility, lag features, target construction
4. **Modeling** — Naive, GARCH(1,1), Linear Regression (±sentiment)
5. **Evaluation** — MAE, RMSE, QLIKE comparison
6. **Visualization** — Time series, scatter, model comparison plots

## Data Sources
- **Stock**: Yahoo Finance (AAPL, 2020–2025)
- **News**: [Kaggle - Apple Stock Financial News](https://www.kaggle.com/datasets/frankossai/apple-stock-aapl-historical-financial-news-data)

## Models
| Model | Description |
|-------|-------------|
| Naive (Persistence) | vol_{t+1} = vol_t |
| GARCH(1,1) | Conditional volatility estimation |
| LinReg (No Sentiment) | Lagged volatility features only |
| LinReg (With Sentiment) | Lagged vol + sentiment scores |

## Metrics
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **QLIKE**: Quasi-Likelihood loss (standard in volatility forecasting)
