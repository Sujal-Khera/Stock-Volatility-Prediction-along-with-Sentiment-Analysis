# Strict Analytical Review

## Scope

Primary files reviewed:
- `progress_log.md`
- `README.md`
- `notebooks/pipeline.ipynb`

Cross-check files used to verify claims:
- `main.py`
- `src/data_collection.py`
- `src/preprocessing.py`
- `src/feature_engineering.py`
- `src/modeling.py`
- `src/evaluation.py`
- `requirements.txt`
- `data/processed/merged_data.csv`
- `data/processed/features.csv`
- `outputs/model_comparison.csv`

---

## 1. Strict Verdict

Your project is not weak. In fact, the core work is stronger than the notebook and README make it look.

What is weak right now is synchronization, reproducibility, and methodological clarity.

The biggest issue is this:

1. `progress_log.md` says you moved to a stronger v2 pipeline.
2. `main.py` and most `src/` modules confirm that a stronger v2 pipeline does exist.
3. `README.md` and `notebooks/pipeline.ipynb` still describe or execute a mixed / outdated version.

That means a reviewer can no longer answer a basic question with confidence:

"Which version of the experiment should I trust?"

Until that is fixed, even good results look questionable.

---

## 2. What You Have Done Currently

This is what you have actually built, based on the files and processed outputs:

1. You built a modular AAPL volatility prediction pipeline with separate stages for data collection, preprocessing, feature engineering, modeling, evaluation, and visualization.
2. You moved beyond a simple v1 setup and now have a stronger v2 implementation in code:
   - aligned stock/news window to 2021-01-01 through late Nov 2024
   - left join to preserve trading days
   - missing sentiment fill strategy
   - 31 engineered feature columns
   - 8 models total including RF and GBR with and without sentiment
   - R2 and Diebold-Mariano testing
3. You generated processed datasets:
   - `merged_data.csv` has 982 rows from `2021-01-05` to `2024-11-27`
   - `features.csv` has 956 rows and 31 feature columns
4. You generated outputs and comparison tables showing:
   - Naive persistence is still the best overall model
   - sentiment helps Gradient Boosting more than Linear Regression
   - the claimed v2 result table in `progress_log.md` matches `outputs/model_comparison.csv`
5. You documented the reasoning process in more detail than most student projects do.

So the current state is not "unfinished."

The real state is:

"A reasonably strong v2 implementation exists, but the project story told by the README and notebook is behind the implementation."

---

## 3. Highest Priority Findings

### Critical 1: Artifact mismatch breaks reproducibility

Evidence:
- `progress_log.md:206-226` says you changed to 2021-2024, left join, 31 features, 8 models, R2, and DM test.
- `main.py:46-56`, `src/preprocessing.py:154-215`, `src/modeling.py:307-389`, and `src/evaluation.py:109-209` support those v2 claims.
- `README.md:41-63` still documents only the older setup.
- `notebooks/pipeline.ipynb` still requests `2020-01-01` to `2025-12-31`, still says inner join in markdown, and still narrates only 4 models.

Strict question:
- If a professor runs the notebook and reads the README, are they reproducing your reported result or an older / hybrid experiment?

Why this matters:
- A project is only as credible as its most visible artifact.

### Critical 2: The notebook is not simply "outdated"; it is hybrid and internally inconsistent

Evidence:
- `pipeline.ipynb Cell 4 line 4` uses the old stock date range.
- `pipeline.ipynb Cell 5 line 2` uses the old news filter.
- `pipeline.ipynb Cell 6 line 7` still says inner join.
- `pipeline.ipynb Cell 14 line 3` calls `run_all_models(...)`, which now runs the v2 model set from `src/modeling.py`.

Strict question:
- Are you aware the notebook is mixing old experimental setup choices with new source code modules?

Why this matters:
- That is the worst kind of inconsistency because the notebook looks coherent while actually running a mixed version.

### Critical 3: You claim "no leakage," but the implementation still has leakage risk

Evidence:
- `progress_log.md:186` says "No data leakage."
- `src/feature_engineering.py:110-115` computes a GARCH feature on the full series before train/test split.
- `src/preprocessing.py:196-199` backward-fills remaining missing sentiment values at the start.

Strict questions:
- How can the "no leakage" claim stand if `garch_vol` is estimated using the entire sample before splitting?
- Why is backward fill acceptable for an initial sentiment gap when it injects future information into earlier rows?

Why this matters:
- If leakage exists, the significance of your v2 results is less trustworthy.

---

## 4. Detailed Review of `progress_log.md`

### Lines 1-4

Observation:
- You present this as a continuously updated source of reasoning.

Question:
- If this is the continuously updated truth source, why are the README and notebook not kept in sync with it?

Improvement:
- Add a small "project status" block at the top:
  - `Implementation status: v2`
  - `Notebook status: outdated / synced`
  - `README status: outdated / synced`

### Lines 7-21

Observation:
- The problem statement is clear and the motivation is reasonable.

Questions:
- Line 11: when you say "predict rolling 5-day volatility," do you mean:
  - next-day value of a rolling 5-day volatility series
  - or true 5-day-ahead volatility?
- Line 20: why is `vol_21d` called optional if it later becomes part of the implemented feature set?

Improvement:
- Define the target mathematically and in plain English:
  - `target_vol_5d(t) = rolling_std(log_return, 5) at t+1`

### Lines 25-48

Observation:
- The data source choices are reasonable.

Questions:
- Line 32: why was the original period set to `2020-01-01` to `2025-12-31` when the news data does not support that full range?
- Line 36: "reliable" is too broad. Did you validate `yfinance` output against another source, or are you assuming reliability?
- Line 45: if pre-computed sentiment is used, why is `vaderSentiment` still in `requirements.txt:8`?
- Line 47: "Nearly 9 years of data" is true for the raw dataset, but not true for the filtered experiment used later. Why not clearly separate raw coverage from modeled coverage?

Improvement:
- Split this into:
  - raw source coverage
  - final modeling coverage

### Lines 52-64

Observation:
- v1 preprocessing logic is explained clearly, but it later conflicts with v2.

Questions:
- Line 57: did stock prices actually contain missing values that needed forward fill, or is this a defensive step that was never needed?
- Line 59: why use simple mean sentiment and not article-weighted, recency-weighted, or extreme-event-sensitive aggregation?
- Line 60: why was an inner join considered preferable at first when financial news often matters on days without large article counts?
- Line 64: later, in v2, you do imputation-like filling. What changed in your methodological principle?

Improvement:
- Add a short "Why v1 failed" note immediately after the v1 preprocessing section.

### Lines 68-87

Observation:
- The feature section is readable, but it hides one big issue.

Questions:
- Line 77 and line 81: how do you justify using `vol_5d_lag1` to predict `target_vol_5d` when the rolling windows overlap heavily?
- Line 84: if volatility clustering is this strong, how will you distinguish genuine sentiment signal from a mechanical persistence effect?
- Line 86: yes, `shift(-1)` avoids direct target leakage, but does it solve the overlapping-window dependence issue? No. Have you acknowledged that anywhere?

Improvement:
- Explicitly admit that this target is highly persistent and that outperforming naive persistence is intentionally difficult.

### Lines 90-113

Observation:
- The v1 model set is fine as a starting point.

Questions:
- Line 100: why was GARCH chosen to predict a smoothed rolling target instead of conditional variance directly?
- Line 105-111: why was Linear Regression the only ML model in v1 if your main question was whether sentiment adds predictive value?
- Line 113: why only a single 80/20 split instead of walk-forward validation?

Improvement:
- Mention that v1 was a baseline design, not the final experimental design.

### Lines 117-128

Observation:
- The metric choice is mostly good.

Questions:
- Line 126: since you evaluate QLIKE on variance form, why not state that explicitly as "computed on squared volatilities"?
- Line 128: if QLIKE is so important, why are later interpretations still dominated by RMSE discussion?

Improvement:
- State which metric is primary.

### Lines 132-151

Observation:
- Output tracking is useful.

Questions:
- Line 149: the flow says "Sentiment Scoring," but the project uses a dataset with pre-computed sentiment. Are you really scoring, or just aggregating provided scores?
- Line 151: why not specify which pipeline version produced the shown flowchart?

Improvement:
- Rename "Sentiment Scoring" to "Sentiment aggregation / feature extraction" unless you actually compute sentiment yourself.

### Lines 155-188

Observation:
- The v1 findings are written clearly.

Questions:
- Line 158: "Successful (exit code 0)" proves the script ran, not that the experiment is valid. Why phrase it as if success is a methodological result?
- Line 173: sentiment improves RMSE slightly in v1, but line 166 vs line 165 shows only a very tiny difference. Did you test whether that was noise?
- Line 175: correlation is weak. If correlation is weak, why should a linear model be expected to benefit much?
- Line 177-180: this is actually a very important modeling insight. Why is it buried inside observations instead of being elevated into the experimental redesign rationale?
- Line 185: if news ended in Nov 2024, how exactly did v1 handle the long stock-only tail? Dropped rows? Empty joins? This should be explicit.

Improvement:
- Add a compact "v1 lesson learned" subsection before the v2 section.

### Lines 191-226

Observation:
- This is the strongest part of the log because it shows you learned from failure and redesigned the pipeline.

Questions:
- Line 196-198: did you quantify how much those issues affected each metric, or are these diagnoses partly interpretive?
- Line 209: why a rolling 5-day average fill specifically? Why 5 and not 3, 10, or EWMA?
- Line 213: "sentiment dynamics" sounds good, but how did you decide which dynamics to include and which to omit?
- Line 214: why did you include `negative_sentiment x vol` but not a symmetric `positive_sentiment x vol` explanation?
- Line 216: was GARCH used as a feature computed only from the training window, or on the full sample? This question is crucial.
- Line 225-226: did you correct for multiple model comparisons when interpreting the DM test?

Improvement:
- Add a subsection titled "Design choices that still need justification."

### Lines 228-247

Observation:
- The v2 table and sentiment improvement summary are useful, but a few presentation choices are questionable.

Questions:
- Line 235: why is the GBR-with-sentiment RMSE bolded when it is not the best overall RMSE in the table?
- Line 234 vs 233: LinReg with sentiment is slightly worse on RMSE. Are you clearly separating "sentiment helps some nonlinear models" from "sentiment helps in general"? Right now the narrative can be misread.
- Line 247: a p-value of `0.0457` is technically below 0.05, but how robust is that to another split?

Improvement:
- Remove emphasis that could be read as "best overall" when it only means "best among sentiment-enhanced tree models" or "best improvement."

### Lines 249-277

Observation:
- These are strong conclusions, but some are too confident relative to the evidence.

Questions:
- Line 251: can you claim "statistically significant" without showing robustness across rolling or repeated splits?
- Line 253: yes, nonlinear models can capture interactions, but did you test whether they are stable or overfit?
- Line 261: if naive persistence remains best overall, what is the practical case for using the more complex model?
- Line 263: "data alignment was critical" is true. Then why are the README and notebook still aligned to the old setup?
- Line 271-276: the output list is richer than the notebook's visible output cells. Why is the notebook not updated to show these outputs?

Improvement:
- Add a final "limitations" block:
  - one stock only
  - one sentiment source
  - one main split
  - potential leakage checks still needed

---

## 5. Detailed Review of `README.md`

### Lines 1-5

Observation:
- The title and overview are clean, but they undersell the current pipeline.

Questions:
- Why does the overview not mention the current v2 scope: 8 models, 31 features, R2, DM test?
- If this is the first file a reviewer reads, why is it not the most accurate summary?

Improvement:
- Rewrite the overview so it matches the current implementation, not the original idea.

### Lines 6-16

Observation:
- The quick start is incomplete.

Questions:
- Where are the Kaggle authentication steps?
- What Python version was used?
- Does `python main.py` require internet access every run, or can it run from saved local CSVs?
- When launching the notebook, what is the expected working directory?

Improvement:
- Add:
  - Python version
  - Kaggle credential setup
  - note on internet requirement
  - note on whether cached data is reused

### Lines 18-38

Observation:
- The structure block is useful but outdated in comments.

Questions:
- Why does `modeling.py` still say "Naive, GARCH, LinReg (+/- sentiment)" when the source now includes RF and GBR too?
- Why does `evaluation.py` mention only MAE, RMSE, QLIKE when the code now includes R2 and DM?
- Why does `feature_engineering.py` comment mention only rolling vol, lags, target when the code now includes many more sentiment and interaction features?

Improvement:
- Update each comment in the tree so it matches the code.

### Lines 40-46

Observation:
- This phase list is v1-level, not v2-level.

Questions:
- Why is there no mention of left join, missing sentiment fill, interaction features, tree-based models, or DM testing?
- Why does the README still read like a proposal rather than the finished experimental pipeline?

Improvement:
- Expand the pipeline phases to reflect the actual v2 flow.

### Lines 48-50

Observation:
- The data source section is too shallow.

Questions:
- Why does it still say `2020-2025` for stock coverage when the implemented v2 pipeline is aligned to 2021-2024?
- Are you documenting source availability or actual modeling range? Those are not the same thing.

Improvement:
- Separate "raw source range" from "final experiment range."

### Lines 52-58

Observation:
- The model list is outdated.

Questions:
- Where are RF and GBR?
- Why is the README hiding the strongest part of the project?

Improvement:
- Update the table to all 8 models.

### Lines 60-63

Observation:
- The metrics section is incomplete.

Questions:
- Where are R2 and Diebold-Mariano?
- If those are central to the v2 claim, why are they absent from the README?

Improvement:
- Add both and state their role clearly:
  - RMSE / MAE for error magnitude
  - QLIKE for volatility forecast quality
  - R2 for explained variance
  - DM for comparing forecast accuracy between no-sentiment and sentiment variants

---

## 6. Detailed Review of `notebooks/pipeline.ipynb`

Important note:

For the notebook, "line-by-line" is best interpreted as "cell-by-cell and source-line-by-source-line," because notebook JSON line numbers are not meaningful to a reviewer.

### Cell 1

Observation:
- It says the notebook implements the complete pipeline.

Questions:
- Complete which pipeline: v1, v2, or a hybrid?
- Why is the intro not versioned?

Improvement:
- Change the first markdown cell to explicitly say `Notebook status: currently outdated relative to main.py` until synced.

### Cell 2, lines 2-6

Observation:
- Setup is minimal, but a bit fragile.

Questions:
- Why suppress all warnings globally in line 3? What if model fitting warnings are actually informative?
- Why is `sys.path.insert(0, os.path.abspath('..'))` assumed to work regardless of working directory?

Improvement:
- Use a safer project-root resolution strategy and avoid blanket warning suppression.

### Cell 3, lines 4-5

Observation:
- The markdown still describes the old data scope.

Questions:
- Why does this still say `2020-2025` when the v2 pipeline was explicitly aligned to 2021-2024?

Improvement:
- Update the markdown to the actual final experiment range.

### Cell 4, line 4

Observation:
- This code explicitly requests `start='2020-01-01', end='2025-12-31'`.

Questions:
- Why are you overriding the newer defaults in `src/data_collection.py:15-16` with an older and weaker date range?
- If the news pipeline is limited to late 2024, what exactly are you expecting from the 2025 stock tail here?

Improvement:
- Make the notebook use the same date range as `main.py`.

### Cell 5, line 2

Observation:
- This code explicitly requests `filter_from='2020-01-01'`.

Questions:
- Why is the notebook forcing the old experimental range when `main.py` uses `2021-01-01`?
- Are you trying to reproduce v1 or v2 here?

Improvement:
- Match `main.py` or clearly label the notebook as `v1_exploration.ipynb`.

### Cell 6, line 7

Observation:
- The markdown still says "Merge on date (inner join)."

Questions:
- Why is the notebook documenting a method that the project itself later rejects?
- If you already know inner join was harmful, why leave it in the notebook?

Improvement:
- Replace this with the actual v2 explanation:
  - left join on trading days
  - preserve price observations
  - fill sentiment carefully

### Cell 7

Observation:
- This cell is fine as a preprocessing call, but it lacks sanity checks.

Questions:
- Why not print missing counts before and after forward fill?
- Why not confirm that dates are sorted and unique?

Improvement:
- Add simple validation prints or assertions.

### Cell 8

Observation:
- Aggregation is shown, but the notebook does not explain the richer daily stats now produced by preprocessing.

Questions:
- Why not show `article_count`, `sentiment_intraday_std`, or range-based features here?

Improvement:
- Display more than just the first rows. Show summary statistics and a few specific dates.

### Cell 9, lines 2-5

Observation:
- The merge step prints shape and date range, which is good.

Questions:
- Why does the notebook only describe `Close`, `log_return`, and `sentiment_score` in line 5?
- Why not inspect `article_count` and `has_news`, especially when data coverage was a major v2 concern?

Improvement:
- Add coverage diagnostics:
  - percentage of days with actual news
  - number of zero-article days
  - missing sentiment count before fill

### Cell 10

Observation:
- The markdown is now too small for the real feature set.

Questions:
- Why does the notebook mention only rolling vol, lags, and target when the code now creates a much richer feature set?

Improvement:
- Update the feature markdown to reflect the v2 features, or explicitly say "full feature list printed by source module."

### Cell 11, line 3

Observation:
- This call actually imports the richer current `engineer_features(...)`, so the code path is more advanced than the markdown around it.

Questions:
- Did you realize the notebook narrative is outdated even though the imported source function is newer?
- Should a reader trust the markdown or the code behavior?

Improvement:
- Sync markdown and code so they tell the same story.

### Cell 12

Observation:
- A correlation heatmap is useful, but this is a limited one.

Questions:
- Why only a small hand-picked subset of columns?
- Why not show the richer v2 heatmap already implemented in `src/visualization.py`?

Improvement:
- Either remove this simple heatmap or clearly label it as a quick preview, not the main v2 correlation analysis.

### Cell 13

Observation:
- The markdown model table is outdated.

Questions:
- Why does it still list only 4 models when `run_all_models(...)` now executes 8?

Improvement:
- Update the markdown table.

### Cell 14, line 3

Observation:
- This executes the full current model runner, so the code and markdown now disagree directly.

Questions:
- Why is the notebook using v2 modeling code while still narrating v1 models?

Improvement:
- Sync the explanatory text before this cell.

### Cell 15

Observation:
- The evaluation markdown is incomplete.

Questions:
- Why are R2 and DM missing?

Improvement:
- Update the metric section to match `src/evaluation.py`.

### Cell 16, lines 3-5

Observation:
- This calls the newer evaluation function, but the notebook display is still limited.

Questions:
- Why highlight only MAE, RMSE, and QLIKE when the evaluation table now includes R2 too?
- Why not explicitly show the sentiment-improvement table generated by evaluation?

Improvement:
- Add a second display block for the sentiment-improvement CSV or in-memory results.

### Cells 18-23

Observation:
- These visualize only part of the current output set.

Questions:
- Where are the v2 visuals:
  - `correlation_heatmap.png`
  - `sentiment_improvement.png`
  - `feature_importance.png`
- Why does the notebook still stop at 6 outputs when the project now reports 11 outputs in `progress_log.md:265-276`?

Improvement:
- Add cells to show the new outputs, or replace these single-output cells with one compact gallery section.

### Cell 25, lines 10-18

Observation:
- This summary logic is fragile.

Questions:
- Why are you comparing the first `No Sentiment` row with the first `With Sentiment` row after sorting, instead of comparing model-family pairs directly?
- What happens if the sort order changes and the first pair is no longer the intended family?

Improvement:
- Compare paired model families explicitly:
  - LinReg no vs yes
  - RF no vs yes
  - GBR no vs yes

### Cell 25, lines 20-22

Observation:
- You print correlation between `sentiment_score` and `vol_5d`, not the target.

Questions:
- Is that what you want to emphasize, or should you also show correlation with `target_vol_5d` for the actual forecasting question?

Improvement:
- Show both:
  - contemporaneous correlation
  - next-day target correlation

---

## 7. Cross-Check Findings From Implementation

These are not from the three requested review files directly, but they matter because they affect whether the claims in those files are trustworthy.

### Finding A: Potential look-ahead leakage in GARCH feature construction

Evidence:
- `src/feature_engineering.py:110-115`

Issue:
- `garch_vol` is computed on the full return series before the train/test split happens in `src/modeling.py:320`.

Strict question:
- How can this feature be called out-of-sample safe if the GARCH parameters are estimated using future data?

Why it matters:
- This can artificially strengthen model performance, especially for models using `garch_vol_lag1`.

Improvement:
- Compute GARCH features inside a walk-forward or train-only framework.

### Finding B: Backward fill can leak future sentiment into early rows

Evidence:
- `src/preprocessing.py:196-199`

Issue:
- Backward fill is used as an edge-case cleanup after rolling fill and forward fill.

Strict question:
- If the earliest rows had missing sentiment, why is future sentiment allowed to populate them?

Why it matters:
- This is small in row count, but conceptually it weakens the "no leakage" claim.

Improvement:
- Drop leading missing rows instead of backward filling them.

### Finding C: `abs_sentiment_dev` seems conceptually wrong

Evidence:
- `src/feature_engineering.py:134-135`

Issue:
- You compute `abs_sentiment_dev = (sentiment_score - 0.5).abs()`.

Strict question:
- If `Sentiment_Polarity` is on `[-1, 1]`, why is the neutral point `0.5` instead of `0.0`?

Why it matters:
- This feature may be misdefined and distort model inputs.

Improvement:
- Verify the sentiment scale and change the neutral anchor accordingly.

### Finding D: The "first CSV found" logic is fragile

Evidence:
- `src/data_collection.py:88-103`

Issue:
- The code reads the first CSV found in the Kaggle download folder.

Strict question:
- What happens if the dataset later includes multiple CSV files or metadata CSVs?

Improvement:
- Select the file by expected schema or filename, not by "first found."

### Finding E: Fresh-run save order bug risk in evaluation

Evidence:
- `src/evaluation.py:199-205`

Issue:
- `sentiment_improvement.csv` is saved before `os.makedirs(save_dir, exist_ok=True)` is called.

Strict question:
- What happens on a clean machine where `outputs/` does not yet exist?

Improvement:
- Create `save_dir` before any write.

### Finding F: Unused dependency creates confusion

Evidence:
- `requirements.txt:8`
- only mention of VADER in the repo is `progress_log.md:45`

Issue:
- `vaderSentiment` is listed as a dependency even though the current pipeline uses pre-computed Kaggle sentiment.

Strict question:
- Is VADER part of the real pipeline, a leftover dependency, or a planned fallback?

Improvement:
- Remove it or explain why it remains.

---

## 8. Questions You Should Be Ready To Answer In A Viva / Review

1. Why is naive persistence still best overall if your richer models are more sophisticated?
2. Is the gain from sentiment practically useful, or only statistically interesting in one model family?
3. Why is the notebook still using older dates if the main pipeline has moved to v2?
4. How do you defend the claim of "no leakage" given the current GARCH feature construction and backward fill?
5. Why is the target defined as next-day rolling 5-day volatility instead of a non-overlapping future volatility target?
6. Why should mean daily sentiment be the main aggregation if news impact is asymmetric and event-driven?
7. Why does sentiment help Gradient Boosting but not Linear Regression?
8. How robust is the DM significance if you repeat the experiment with rolling splits?
9. What is the business or risk-management reason to prefer a worse-average but sentiment-aware model?
10. If the README and notebook disagree with the code, which artifact should a reviewer trust?

---

## 9. How To Make It Better

### Immediate fixes

1. Sync `README.md`, `notebooks/pipeline.ipynb`, and `progress_log.md` to the same pipeline version.
2. Decide whether the notebook is:
   - the canonical final pipeline notebook
   - or an archived v1 exploration notebook
3. Remove or explain unused dependencies.
4. Add reproducibility instructions for Kaggle authentication and environment setup.

### Methodology fixes

1. Remove backward fill for early missing sentiment rows.
2. Rebuild the GARCH-derived feature without full-sample leakage.
3. Recheck the `abs_sentiment_dev` definition and the sentiment scale.
4. Consider a non-overlapping future volatility target if you want a cleaner forecasting claim.

### Evaluation fixes

1. Add rolling-origin or walk-forward validation.
2. Report stability of the sentiment effect across splits, not just one split.
3. Separate:
   - best overall predictor
   - best sentiment-aware predictor
4. Add regime-based evaluation:
   - high-volatility days
   - earnings / major news windows
   - low-news vs high-news days

### Presentation fixes

1. Rewrite the README so it describes the current final system.
2. Turn the notebook into a polished story:
   - exact data range
   - why v1 changed to v2
   - what each feature family means
   - why naive remains hard to beat
3. Add a final limitations section in both README and progress log.
4. Use plain ASCII or verified UTF-8 consistently because some symbols currently render badly in Windows terminal output.

---

## 10. Bottom Line

Your strongest achievement is not the RMSE table by itself.

Your strongest achievement is that you actually iterated:
- you identified why v1 was weak,
- redesigned the pipeline,
- built a richer modular implementation,
- and produced evidence that sentiment helps some nonlinear models.

Your weakest point is not the model.

Your weakest point is that the project currently tells three different stories:
- the log tells the v2 story,
- the code mostly implements the v2 story,
- the README and notebook still tell an older or mixed story.

Fix that first.

After that, the next most important task is leakage-proof validation. Until that is tightened, your best result is interesting, but still question-worthy in exactly the way a strict reviewer would challenge.
