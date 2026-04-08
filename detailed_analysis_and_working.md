# Sentiment-Augmented Stock Volatility Prediction

This document explains the project in easy and complete terms. The goal is to make the full workflow understandable to a faculty member, student, or reviewer who wants to know:

- what problem we studied
- what data we used
- what we implemented
- how the code works
- what results we obtained
- what those results mean

The explanation below follows the implemented pipeline in `main.py` and the supporting modules in `src/`.

For reader clarity, this document refers to the model named `LinReg` in the code as **Additive Regression Baseline**. This helps avoid the common misunderstanding that "linear regression" means only a single straight line on a time-series chart. In the code, it is still the standard `LinearRegression` model.

---

## 3. Problem Statement

The project studies whether **financial news sentiment** can help predict **AAPL stock volatility**.

Here, volatility does not mean whether the stock goes only up or down. It means **how much the stock moves**, or how unstable the stock price is over a short period.

### Main question

Can we improve short-term AAPL volatility forecasting by adding news sentiment features to traditional price-based features?

### Why this problem matters

Volatility prediction is useful because it helps in:

- risk management
- portfolio decisions
- options pricing
- understanding market uncertainty

### Why AAPL was chosen

Apple (`AAPL`) is a strong choice because:

- it is a highly traded stock
- it receives heavy news coverage
- it has enough historical market data
- it is a well-known benchmark for financial modeling

### What exactly we predict

The project predicts:

- `target_vol_5d`: the **next day's 5-day rolling volatility**

In simple words:

- first we compute daily log returns
- then we compute 5-day rolling volatility from those returns
- then we try to predict tomorrow's 5-day volatility

So this is a **one-step-ahead volatility forecasting problem**.

---

## 4. Methodology (Description/Diagram)

The pipeline follows six main phases:

1. Collect stock price data and news data
2. Clean and align both datasets
3. Create volatility and sentiment-based features
4. Train multiple forecasting models
5. Evaluate model performance using error metrics and significance testing
6. Generate plots and summaries for interpretation

### Methodology diagram

![Methodology Flowchart](outputs/methodology_flowchart.png)

### Step-by-step methodology

| Step | What we did | Why we did it |
|---|---|---|
| Data collection | Downloaded AAPL stock data and loaded Apple news sentiment data | To combine market behavior with external news information |
| Preprocessing | Cleaned dates, computed log returns, aggregated daily sentiment, merged the datasets | To build one analysis-ready table |
| Feature engineering | Built volatility features, sentiment features, interaction features, and prediction target | To represent both market memory and news effects |
| Modeling | Trained 8 models including baseline, econometric, linear, and tree-based models | To compare simple and advanced forecasting methods |
| Evaluation | Measured MAE, RMSE, QLIKE, and R2; used Diebold-Mariano test | To judge both forecasting accuracy and statistical significance |
| Visualization | Created plots for volatility, sentiment relationship, model comparison, and predictions | To make the results easier to understand |

### Pipeline entry point

The project is run through `main.py`, which calls all major stages in sequence:

```python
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

stock_processed = preprocess_stock(stock_df)
sentiment_daily = aggregate_daily_sentiment(news_df)
merged = merge_stock_sentiment(stock_processed, sentiment_daily)
features = engineer_features(merged, windows=[5, 21])
results = run_all_models(features, target="target_vol_5d", train_ratio=0.8)
comparison = evaluate_models(results, save_dir="outputs")
generate_all_plots(features, results, comparison, save_dir="outputs")
```

This is the backbone of the whole project.

---

## 5. Data Description Used for the Purpose

Two main datasets were used.

### 5.1 Stock market data

| Item | Value |
|---|---|
| Source | Yahoo Finance via `yfinance` |
| Stock | `AAPL` |
| Raw period used in current implementation | 2021-01-04 to 2024-11-27 |
| Rows | 983 |
| Columns | 6 |
| Main fields | `Open`, `High`, `Low`, `Close`, `Volume`, `Date` |

### 5.2 News sentiment data

| Item | Value |
|---|---|
| Source | Kaggle Apple financial news dataset |
| Filtered period used in current implementation | 2021-01-03 to 2024-11-27 |
| Rows | 29,398 |
| Columns | 10 |
| Important fields | Date, Headline, Sentiment_Polarity, Sentiment_Negative, Sentiment_Neutral, Sentiment_Positive |

### 5.3 Why these two sources were used together

The project is based on the idea that:

- stock prices capture what the market has already done
- news sentiment may capture what market participants are feeling or reacting to

Using both together allows the model to test whether sentiment adds useful information beyond past volatility alone.

### 5.4 Processed datasets created in the pipeline

After preprocessing and feature engineering, the project produced the following main datasets:

| Dataset | Rows | Columns | Date Range | Purpose |
|---|---:|---:|---|---|
| `data/processed/merged_data.csv` | 982 | 17 | 2021-01-05 to 2024-11-27 | Aligned stock + daily sentiment table |
| `data/processed/features.csv` | 956 | 40 | 2021-02-10 to 2024-11-26 | Final modeling dataset |

### 5.5 Coverage quality after alignment

One of the improvements in the current implementation is that almost all trading days are preserved.

| Measure | Value |
|---|---:|
| Trading days in merged data | 982 |
| Days with actual news coverage | 99.69% |
| Days with zero article count | 3 |

This is important because older versions of the pipeline lost many rows through stricter date matching. The current version keeps almost all market days.

---

## 6. Implementation (with relevant coding)

This section explains what was implemented in the code and why each step matters.

### 6.1 Data collection

The project collects:

- stock prices using `yfinance`
- Apple-related sentiment news using a Kaggle dataset

Relevant logic:

```python
df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
dataset_path = kagglehub.dataset_download(
    "frankossai/apple-stock-aapl-historical-financial-news-data"
)
```

### Why this step matters

- `yfinance` provides adjusted stock market history
- the Kaggle dataset already contains sentiment scores, so the project can focus on analysis instead of building a separate sentiment classifier

---

### 6.2 Preprocessing

Preprocessing is where raw data becomes usable modeling data.

#### (a) Converting prices into log returns

Relevant code:

```python
df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
```

### Why log returns were used

- raw stock prices are usually non-stationary
- returns are more suitable for time-series modeling
- log returns are standard in finance
- volatility is usually computed from returns, not raw prices

In easy terms:

- raw `Close` price tells us the level of the stock
- `log_return` tells us the daily change in the stock
- daily change is more useful than raw level for volatility modeling

#### (b) Aggregating sentiment to daily level

Relevant logic:

```python
daily = df.groupby("Date").agg(
    sentiment_score=("Sentiment_Polarity", "mean"),
    sentiment_intraday_std=("Sentiment_Polarity", "std"),
    sentiment_min=("Sentiment_Polarity", "min"),
    sentiment_max=("Sentiment_Polarity", "max"),
    article_count=("Sentiment_Polarity", "count"),
)
```

### Why daily aggregation was needed

News arrives article by article, but stock volatility is modeled day by day. So the sentiment data had to be aggregated to the daily level.

The project uses:

- daily mean sentiment
- daily disagreement in sentiment
- number of articles
- extreme sentiment values within the day

#### (c) Merging stock and news data

Relevant logic:

```python
merged = stock_df.join(sentiment_df, how="left")
merged["has_news"] = merged["sentiment_score"].notna().astype(int)
```

### Why left join was used

The project uses a **left join** so that all stock trading days are kept.

This was an important design choice because:

- stock data exists every trading day
- news does not necessarily exist every trading day
- dropping trading days would reduce the sample size and remove useful price information

#### (d) Filling missing sentiment days

Relevant logic:

```python
rolling_fill = merged[col].rolling(window=5, min_periods=1).mean()
merged[col] = merged[col].fillna(rolling_fill)
merged[col] = merged[col].ffill()
merged[col] = merged[col].bfill()
```

### Why missing sentiment was filled

The sentiment series is less complete than the stock series. Instead of deleting those rows, the project fills missing sentiment using a recent rolling average.

This helps because:

- it preserves trading-day continuity
- it avoids losing stock observations
- it gives the model a recent sentiment context

At the same time, this is an imputation step, so it should be interpreted as an estimate, not an actual observed sentiment value.

---

### 6.3 Stationarity and transformation

Stationarity is an important time-series concept.

A stationary series behaves more consistently over time, especially in terms of:

- mean
- variance
- dependence structure

### What we did related to stationarity

The project did not run a formal stationarity test such as ADF or KPSS in the current code.

However, it did apply a standard transformation that helps:

- raw `Close` prices were converted into `log_return`

This matters because:

- raw prices are usually non-stationary
- returns are much more suitable for volatility modeling
- GARCH models are normally fitted on returns, not raw prices

So, in practical terms, the project **partly stationarized the market series by working with returns instead of price levels**.

---

### 6.4 Feature engineering

Feature engineering is the most important middle step in the project because it transforms raw market and news data into inputs the models can learn from.

The final dataset contains **31 feature columns** used for prediction, plus target columns.

#### 6.4.1 Volatility-related features

| Feature | Meaning | Why it was selected |
|---|---|---|
| `vol_5d` | 5-day rolling standard deviation of log returns | Represents short-term weekly volatility |
| `vol_5d_lag1` | Previous day's 5-day volatility | Captures volatility persistence |
| `vol_5d_lag5` | 5-day-lagged weekly volatility | Captures one-week memory |
| `vol_21d` | 21-day rolling volatility | Captures longer-term market regime |
| `vol_21d_lag1` | Previous day's 21-day volatility | Adds slower volatility memory |
| `vol_21d_lag5` | 5-day-lagged 21-day volatility | Adds longer memory context |
| `garch_vol` | GARCH(1,1) conditional volatility estimate | Adds an econometric volatility view |
| `garch_vol_lag1` | Previous day's GARCH conditional volatility | Gives the model GARCH-based history |

#### 6.4.2 Core sentiment and article features

| Feature | Meaning | Why it was selected |
|---|---|---|
| `sentiment_score` | Mean daily sentiment polarity | Main summary of daily news tone |
| `sentiment_negative` | Mean negative sentiment score | Measures negativity directly |
| `sentiment_neutral` | Mean neutral sentiment score | Captures neutral or mixed tone |
| `sentiment_positive` | Mean positive sentiment score | Measures positivity directly |
| `article_count` | Number of news articles that day | Measures news intensity |
| `log_article_count` | Log-transformed article count | Reduces skew in article volume |
| `has_news` | 1 if news exists, 0 otherwise | Helps distinguish actual-news vs filled-news days |

#### 6.4.3 Within-day sentiment behavior

| Feature | Meaning | Why it was selected |
|---|---|---|
| `sentiment_intraday_std` | Standard deviation of sentiment within the same day | Measures disagreement across articles |
| `sentiment_min` | Most negative article polarity of the day | Captures worst sentiment inside the day |
| `sentiment_max` | Most positive article polarity of the day | Captures best sentiment inside the day |
| `sentiment_range` | `sentiment_max - sentiment_min` | Measures spread between best and worst sentiment |
| `sentiment_intraday_std_lag1` | Previous day's intraday sentiment spread | Adds memory of news disagreement |
| `sentiment_range_lag1` | Previous day's sentiment range | Captures prior day's news dispersion |

#### 6.4.4 Rolling and dynamic sentiment features

| Feature | Meaning | Why it was selected |
|---|---|---|
| `sentiment_3d` | 3-day rolling mean sentiment | Captures very recent trend |
| `sentiment_5d` | 5-day rolling mean sentiment | Captures short weekly trend |
| `sentiment_10d` | 10-day rolling mean sentiment | Captures medium-term tone |
| `sentiment_vol_5d` | 5-day standard deviation of sentiment | Measures instability of news mood |
| `sentiment_momentum` | 1-day change in sentiment | Captures immediate shift in mood |
| `sentiment_momentum_3d` | 3-day change in sentiment | Captures short trend change |
| `abs_sentiment_dev` | Absolute distance from neutral reference | Tries to capture how extreme sentiment is |
| `sentiment_pn_ratio` | Ratio of positive to negative sentiment | Measures sentiment balance |

#### 6.4.5 Interaction features

| Feature | Meaning | Why it was selected |
|---|---|---|
| `sentiment_x_vol` | `sentiment_score * vol_5d_lag1` | Tests whether sentiment matters more during high-volatility periods |
| `neg_sentiment_x_vol` | `sentiment_negative * vol_5d_lag1` | Tests whether negative news amplifies volatility when the market is already tense |

#### 6.4.6 Target columns

| Target | Meaning | Role in project |
|---|---|---|
| `target_vol_5d` | Next day's 5-day rolling volatility | Main prediction target |
| `target_vol_21d` | Next day's 21-day rolling volatility | Auxiliary target created during feature engineering |

Relevant feature-engineering code:

```python
data["vol_5d"] = data["log_return"].rolling(window=5).std()
data["vol_5d_lag1"] = data["vol_5d"].shift(1)
data["target_vol_5d"] = data["vol_5d"].shift(-1)

data["sentiment_5d"] = data["sentiment_score"].rolling(window=5).mean()
data["sentiment_momentum"] = data["sentiment_score"].diff(1)
data["sentiment_x_vol"] = data["sentiment_score"] * data["vol_5d_lag1"]
```

### Why these features matter overall

The feature design tries to capture three things together:

1. market memory through lagged volatility
2. news tone through sentiment features
3. market-news interaction through combined features

---

### 6.5 Models implemented

The project compares 8 forecasting models.

| Model | Type | Why it was included |
|---|---|---|
| Naive (Persistence) | Baseline | Strong benchmark: tomorrow's volatility is predicted as today's volatility |
| GARCH(1,1) | Econometric | Standard volatility model in finance |
| Additive Regression Baseline (No Sentiment) | Linear ML/statistical model | Tests how well lagged volatility alone works |
| Additive Regression Baseline (With Sentiment) | Linear ML/statistical model | Tests whether sentiment adds value in an additive linear way |
| RF (No Sentiment) | Tree ensemble | Captures nonlinear price-based patterns |
| RF (With Sentiment) | Tree ensemble | Tests nonlinear benefit of sentiment |
| GBR (No Sentiment) | Boosted tree ensemble | Strong nonlinear regression benchmark |
| GBR (With Sentiment) | Boosted tree ensemble | Tests whether sentiment helps most when nonlinear interactions are learned |

### Why multiple models were necessary

One model alone cannot answer the full research question.

We needed:

- a simple baseline (`Naive`)
- a classical finance model (`GARCH`)
- an interpretable model (`Additive Regression Baseline`, implemented using Linear Regression)
- nonlinear ensemble models (`Random Forest`, `Gradient Boosting`)

This allows us to compare:

- traditional vs machine learning approaches
- linear vs nonlinear learning
- no-sentiment vs with-sentiment versions

#### Example: linear model implementation

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(train[feature_cols].values)
X_test = scaler.transform(test[feature_cols].values)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
predictions = np.maximum(predictions, 0)
```

#### Example: gradient boosting implementation

```python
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
```

### Why Gradient Boosting is important in this project

Gradient Boosting can learn:

- nonlinear behavior
- threshold effects
- interactions between sentiment and market stress

This is especially relevant because sentiment does not affect volatility in a perfectly straight-line way. It tends to matter more in particular market conditions, and boosted trees are better at capturing such patterns.

---

### 6.6 Evaluation metrics

The models are evaluated using both general regression metrics and volatility-specific metrics.

| Metric | Meaning | Why it is used |
|---|---|---|
| MAE | Mean Absolute Error | Measures average error size in an easy-to-understand way |
| RMSE | Root Mean Squared Error | Penalizes large errors more heavily |
| QLIKE | Quasi-Likelihood loss | Common in volatility forecasting literature |
| R2 | Goodness of fit | Shows how much variation is explained |
| Diebold-Mariano test | Statistical test between two forecasting models | Checks whether improvement is statistically meaningful |

Relevant evaluation code:

```python
row = {
    "Model": name,
    "MAE": mae(actual, predicted),
    "RMSE": rmse(actual, predicted),
    "QLIKE": qlike(actual, predicted),
    "R2": r_squared(actual, predicted),
}
```

For sentiment comparison, the project also compares the no-sentiment and with-sentiment versions of the same model family:

```python
dm_result = diebold_mariano_test(
    no_sent["actuals"], no_sent["predictions"], with_sent["predictions"]
)
```

### Why this evaluation design is strong

It does not stop at:

- "Which model has lower RMSE?"

It also asks:

- "Does sentiment really help?"
- "Is that improvement meaningful or just random?"

---

## 7. Result

### 7.1 Train-test setup

The final modeling dataset was split chronologically:

| Split | Rows | Date Range |
|---|---:|---|
| Training set | 764 | 2021-02-10 to 2024-02-23 |
| Test set | 192 | 2024-02-26 to 2024-11-26 |

Chronological splitting was used instead of random shuffling because this is a time-series forecasting task.

### 7.2 Main model comparison

The final result table from `outputs/model_comparison.csv` is:

| Model | MAE | RMSE | QLIKE | R2 |
|---|---:|---:|---:|---:|
| Naive (Persistence) | 0.002647 | 0.004582 | 0.302688 | 0.545467 |
| Additive Regression Baseline (No Sentiment) | 0.004150 | 0.005813 | 0.398681 | 0.268486 |
| Additive Regression Baseline (With Sentiment) | 0.004206 | 0.005814 | 0.463506 | 0.268282 |
| GBR (With Sentiment) | 0.004442 | 0.005950 | 0.513927 | 0.233646 |
| RF (With Sentiment) | 0.004398 | 0.005990 | 0.463603 | 0.223189 |
| RF (No Sentiment) | 0.004385 | 0.006057 | 0.434166 | 0.205675 |
| GBR (No Sentiment) | 0.004737 | 0.006473 | 0.452858 | 0.092937 |
| GARCH(1,1) | 0.005463 | 0.006756 | 0.440764 | 0.011738 |

### 7.3 Visual comparison of model performance

![Model Comparison Bars](outputs/model_comparison_bars.png)

#### Easy analysis of the model comparison chart

This chart compares all models using the main evaluation metrics.

What we can understand from it:

- the **Naive (Persistence)** model has the lowest error overall
- this means volatility is highly persistent, so today's volatility is already a very strong clue for tomorrow
- the more complex models do not beat the naive model overall, which is common in finance
- among the machine learning models, the sentiment-enhanced versions of `RF` and `GBR` perform better than their no-sentiment counterparts

In easy terms:

- the stock's recent volatility history is still the strongest signal
- sentiment is useful, but it does not replace volatility memory

### 7.4 Sentiment improvement across model families

From `outputs/sentiment_improvement.csv`:

| Model Type | RMSE Improvement (%) | MAE Improvement (%) | DM p-value | Significant |
|---|---:|---:|---:|---|
| Additive Regression Baseline | -0.01 | -1.36 | 0.9945 | No |
| RF | 1.11 | -0.29 | 0.6674 | No |
| GBR | 8.08 | 6.22 | 0.0457 | Yes |

### 7.5 Sentiment improvement plot

![Sentiment Improvement](outputs/sentiment_improvement.png)

#### Easy analysis of the sentiment improvement chart

This chart focuses only on one question:

- what happens when sentiment features are added to each model family?

What the bars tell us:

- the Additive Regression Baseline does not improve with sentiment
- `RF` improves slightly
- `GBR` improves the most

Why this matters:

- the Additive Regression Baseline can only model additive straight-line relationships between the features and the target
- Random Forest can model nonlinear patterns, so it uses sentiment a little better
- Gradient Boosting can learn more refined nonlinear interactions, so it benefits the most

Simple interpretation:

- sentiment does not help every model equally
- sentiment is more useful when the model is flexible enough to learn complex market-news interactions

### 7.6 Volatility behavior over time

![Rolling Volatility](outputs/rolling_volatility.png)

#### Easy analysis of the rolling volatility plot

This plot shows how AAPL volatility changes over time.

It usually contains:

- a 5-day rolling volatility line
- a 21-day rolling volatility line

What it tells us:

- volatility is not constant
- there are calm periods and stressed periods
- the 5-day line reacts faster to sudden changes
- the 21-day line is smoother and shows the broader risk regime

Why it is useful:

- it confirms that volatility clustering exists
- it explains why lagged volatility is such a strong predictor
- it shows why a naive persistence baseline can be difficult to beat

In simple words:

- when volatility goes up, it often stays high for some time
- when volatility is low, it often stays calm for some time

### 7.7 Relationship between sentiment and volatility

The sentiment-volatility scatter plot shows:

- weak negative relationship
- correlation around `-0.1757`
- negative trend slope, meaning more positive sentiment tends to be associated with slightly lower volatility

![Sentiment vs Volatility](outputs/sentiment_vs_volatility.png)

#### Easy analysis of the sentiment vs volatility plot

This plot compares:

- x-axis: daily sentiment score
- y-axis: 5-day rolling volatility

The downward trend line means:

- when sentiment becomes more positive, volatility tends to become slightly lower
- when sentiment becomes more negative, volatility tends to become slightly higher

The correlation is weak, not strong.

That tells us:

- sentiment alone is not enough to explain volatility
- but it still carries a small useful signal

Why the points are scattered:

- volatility depends on many things, not just sentiment
- market structure, previous volatility, earnings, macro news, and investor behavior all matter

Simple interpretation:

- bad news usually brings more uncertainty
- more uncertainty often means higher volatility
- but the effect is not perfectly clean or consistent every day

### 7.8 Actual vs predicted comparison

![Actual vs Predicted](outputs/actual_vs_predicted.png)

#### Easy analysis of the actual vs predicted plot

This figure compares the true volatility values with the values predicted by each model on the test set.

What we look for:

- whether the predicted line follows the actual line
- whether the model captures major spikes and drops
- whether the model is too smooth or too noisy

What this plot usually shows in this project:

- the naive model tracks the actual pattern surprisingly well
- more complex models often smooth the series more
- some models miss the sharper volatility spikes

Why it is important:

- summary metrics like RMSE are useful, but this plot shows behavior over time
- a model may have acceptable average error but still miss the important high-volatility periods

In easy terms:

- this plot helps us see whether the model "moves with the market" or not

### 7.9 Feature importance plot

![Feature Importance](outputs/feature_importance.png)

#### Easy analysis of the feature importance plot

This plot shows which features mattered most in the sentiment-enabled models.

What we generally expect to see:

- lagged volatility features remain very important
- interaction terms such as `sentiment_x_vol` or `neg_sentiment_x_vol` may appear high
- rolling sentiment features can also matter in nonlinear models

What that means:

- the model is still relying heavily on volatility history
- sentiment helps more when combined with market stress features
- raw sentiment alone is not always the strongest feature

Simple interpretation:

- the model is not saying "sentiment alone predicts volatility"
- it is saying "sentiment becomes useful in context"

### 7.10 Correlation heatmap

![Correlation Heatmap](outputs/correlation_heatmap.png)

#### Easy analysis of the correlation heatmap

This heatmap shows how the features move with each other.

What it helps us understand:

- which volatility features are strongly related to the target
- whether sentiment features have positive or negative relationship with volatility
- whether some engineered features are highly related to one another

Why this is useful:

- it gives an early idea of which features may be informative
- it helps us understand redundancy and feature overlap
- it supports the observation that lagged volatility is a strong driver

Simple interpretation:

- darker and stronger colors show stronger relationships
- in this project, volatility-related features are expected to have stronger direct relation with the target than sentiment features

### 7.11 Sentiment and price over time

![Sentiment and Price Time Series](outputs/sentiment_timeseries.png)

#### Easy analysis of the sentiment and price time series plot

This plot places stock price and sentiment trend on the same timeline.

What it helps us see:

- whether major sentiment shifts happen near visible stock changes
- whether sentiment trends are smooth or unstable
- whether long positive or negative news periods appear alongside market moves

Why this matters:

- it gives visual context before modeling
- it helps explain whether sentiment behaves like a noisy short-term signal or a broader market mood signal

Simple interpretation:

- the plot is not meant to prove direct causation
- it helps us visually inspect whether sentiment and market behavior move together at certain periods

---

## 8. Interpretation/Discussion

This section explains what the results mean, not just what the numbers are.

### 8.1 The Naive model is the strongest overall baseline

The best overall RMSE came from:

- `Naive (Persistence)`

This means a very simple rule worked best:

- tomorrow's volatility is often close to today's volatility

Why this happened:

- volatility is highly persistent
- market risk tends to cluster
- short-horizon volatility is hard to beat with complex models

This is actually a meaningful result, not a failure. In finance, strong baselines are common.

### 8.2 Sentiment has a weak direct relationship with volatility

The scatter plot shows a negative slope and a negative correlation.

This suggests:

- more negative sentiment is associated with higher volatility
- more positive sentiment is associated with lower volatility

However, the relationship is **weak**, not strong.

That means sentiment is:

- not the main driver of volatility
- but still a potentially useful supporting feature

### 8.3 Why sentiment barely helps the Additive Regression Baseline

The Additive Regression Baseline uses the standard Linear Regression algorithm, which assumes a mostly straight-line additive relationship between input features and the target.

But sentiment likely affects volatility in a more complex way:

- it may matter only on stressful days
- it may matter more when volatility is already high
- negative news may have stronger effect than positive news

Because of that, a linear model cannot use the sentiment signal very effectively.

That is why:

- `Additive Regression Baseline (With Sentiment)` did not outperform `Additive Regression Baseline (No Sentiment)`

### 8.4 Why sentiment helps Gradient Boosting more

This is one of the most important findings in the project.

`GBR (With Sentiment)` improved RMSE by about `8.08%` over `GBR (No Sentiment)`, and that improvement was statistically significant according to the Diebold-Mariano test.

Why this happens:

- Gradient Boosting can learn nonlinear patterns
- it can capture thresholds and interactions
- it can use variables like `sentiment_x_vol` and `neg_sentiment_x_vol` better than a linear model

In simple terms:

- sentiment may not help every day
- but it may help in specific situations
- Gradient Boosting is better at learning those situations

### 8.5 Why Random Forest improves only slightly

Random Forest also captures nonlinear structure, so it does gain from sentiment.

But the improvement is small:

- about `1.11%` RMSE improvement
- not statistically significant in the current test

This suggests that the sentiment signal exists, but not all nonlinear models use it equally well.

### 8.6 Why GARCH underperforms here

GARCH is a classical volatility model, but in this project it did not beat the simpler methods.

Possible reasons:

- GARCH models conditional variance of returns
- the project target is a smoothed rolling volatility series
- those are related, but not exactly the same thing

So GARCH is still a meaningful benchmark, but it is not perfectly matched to this exact target.

### 8.7 What the project tells us overall

The combined evidence suggests:

- price-based volatility memory is the strongest signal
- sentiment alone is not enough
- sentiment becomes more useful when the model can learn nonlinear interactions
- Gradient Boosting is the model that benefits most from sentiment in this implementation

### 8.8 Limitations

No real project is complete without acknowledging its limitations.

Important limitations here include:

- only one stock (`AAPL`) was studied
- only one sentiment dataset was used
- a single chronological split was used instead of repeated walk-forward validation
- missing sentiment was filled rather than always being directly observed
- the current pipeline uses practical transformation for stationarity but does not run formal stationarity tests

These do not invalidate the project, but they define the scope of what can be claimed.

---

## 9. Conclusion

This project built an end-to-end pipeline for **sentiment-augmented stock volatility forecasting** using AAPL stock data and Apple-related news sentiment.

The work included:

- collecting and aligning stock and news data
- computing log returns and volatility measures
- building 31 engineered features
- comparing 8 forecasting models
- evaluating them using both prediction error metrics and significance testing
- visualizing the full pipeline and final results

### Final conclusion

The strongest overall forecasting model in this project is still the **Naive Persistence baseline**, showing that volatility clustering is a dominant force in short-term forecasting.

However, sentiment is not useless.

The analysis shows that:

- sentiment has a weak but meaningful negative relationship with volatility
- sentiment adds little to simple linear models
- sentiment helps most when used in a nonlinear model, especially **Gradient Boosting**

So the final takeaway is:

**News sentiment does not replace market-based volatility information, but it can improve forecasting when the model is flexible enough to learn complex sentiment-volatility interactions.**

### Suggested future improvement directions

If this project is extended further, the next useful steps would be:

1. add formal stationarity tests
2. use walk-forward validation
3. compare with more stocks beyond AAPL
4. test macroeconomic and sector-level variables
5. refine sentiment handling for missing-news days and extreme-event days

---

## Files referenced in this analysis

- `main.py`
- `src/data_collection.py`
- `src/preprocessing.py`
- `src/feature_engineering.py`
- `src/modeling.py`
- `src/evaluation.py`
- `data/processed/merged_data.csv`
- `data/processed/features.csv`
- `outputs/model_comparison.csv`
- `outputs/sentiment_improvement.csv`
