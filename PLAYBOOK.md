# ReStock AI - Project Playbook

Team Forecast Crew, Samsung Innovation Campus (SIC) AI capstone, 2026.

Version 1.3 (Dec 7, 2026). This is a living document: the team always follows the latest version in the repo.

If you are new and confused, read sections 1, 3 and 7 first, then do your first PR (section 7).

---

## 1. One-page overview

**Problem.** Shops lose money in two ways: ordering too much (waste) or too little (stockouts).

**User.** A store or purchasing manager who decides what to order.

**Solution.** ReStock AI forecasts a demand range (low, expected, high) for each product and recommends tomorrow's order quantity, with a plain-language explanation.

**Dataset.** Corporación Favorita retail sales from Kaggle. Our working subsample contains 12 stores and 250 items, covering August 2015 to July 2017.

**What we have built.**
- Data cleaning, EDA and feature engineering.
- A chronological time split and a seasonal-naive baseline (sales from 7 days earlier).
- A LightGBM point-forecast model.
- A deep learning MLP model and configuration experiments.
- A comparison process using the same evaluation rows and metrics.

**What we are completing now.**
- XGBoost comparison and controlled MLP tuning.
- LightGBM quantile forecasts (q10, q50, q90).
- A decision layer that converts forecasts into suggested order quantities and compares promotion-off and promotion-on scenarios.
- A simple explanation layer.
- A small Streamlit application, with deployment tested before Dec 13.
- Final report, slides, code reference and submission materials.

**Instructor guidance (Mr. Mrad).** Data first (EDA, preprocessing, feature engineering), then ML, then DL. The product layer and final presentation build on the completed technical work.

**Important project rule.** We report only results that were actually computed. Planned work, unverified deployment options and assumptions must be labelled clearly.

---

## 2. Big-picture diagram

```text
Kaggle dataset
Corporación Favorita
        |
        v
Working subsample
12 stores, 250 items
Aug 2015 - Jul 2017
        |
        v
Cleaning
dates, duplicates, impossible rows
        |
        v
Features
lags, rolling means, calendar,
promotion and holiday information
        |
        v
Chronological time split
fit -> validation -> test
        |
        +----------------------+----------------------+----------------------+
        |                      |                      |                      |
        v                      v                      v                      v
Naive baseline           LightGBM                XGBoost                 MLP
sales from t-7           point / quantiles        comparison              deep learning
        |                      |                      |                      |
        +----------------------+----------------------+----------------------+
                               |
                               v
                    Model comparison
              same rows, dates and metrics
                               |
                               v
                    Quantile forecasts
                       q10, q50, q90
                               |
                               v
                    Order decision layer
               forecast + stock on hand
                               |
                               v
                  Suggested order quantity
                               |
                               v
                   Explanation layer
             forecast range + main drivers
                               |
                               v
                    Streamlit application
                 Tomorrow's Orders / What-If
                               |
                               v
                  Final report and slides
```

---

## 3. Timeline and gates

All dates are 2026. Amman time is used for official session times and deadlines.

### Completed phases

| Phase / event | Dates | Status / outcome |
|---|---|---|
| Phase 1: Data and baseline | Nov 6 - Nov 23 | Completed |
| Phase 2: Machine learning | Nov 25 - Nov 28 | LightGBM completed |
| Phase 3: Deep learning and comparison | Nov 29 - Dec 1 | MLP work completed; comparison documented |
| Mentoring 1 | Dec 2, 6:45pm Amman | Completed |
| Final Action Plan | Submitted Dec 5 | Completed |
| Mentoring 2 | Dec 6, 6:45pm Amman | Completed |

### Phase 4: Product and model completion

| Phase / event | Dates | Gate |
|---|---|---|
| Phase 4: Model comparison and product layer | Dec 7 - Dec 10 | Finish planned model and product work |
| Feature freeze | Dec 10 | No new features after this date unless something else is cut |

### Phase 5: Final deliverables

| Phase / event | Dates | Team target |
|---|---|---|
| Slides draft | Dec 11 | First complete slide draft |
| Final report, code reference and presentation preparation | Dec 11 - Dec 14 | Complete and review deliverables |
| All deliverables ready | Dec 14 | Internal completion target |
| Submission | Dec 15 | Team submission target |
| Buffer | Dec 16 | Reserved for unexpected issues |
| Official submission deadline | Dec 17, 11pm Amman | Final deadline; emergency fixes only |
| Final pitch | Friday, Dec 18 | Official pitch date; time slot not given yet |

### Official dates versus team targets

- **Official rehearsal:** Dec 13, 6:45pm Amman.
- **Official submission deadline:** Dec 17, 11pm Amman.
- **Official final pitch:** Friday, Dec 18. The time slot has not been provided.
- **Team submission target:** Dec 15.
- **Dec 16:** Buffer day.
- **Dec 17:** Emergency fixes only.

The team aims to finish deliverables before the official deadline. The internal targets are not replacements for the official dates.

### Rules

- If a milestone slips by more than 2 days, tell Raghad immediately. We decide together what to cut.
- Nothing new is added after the Dec 10 feature freeze unless something else is cut.
- If a task is not essential to the final deliverables, it may be dropped to protect the submission.
- The official deadline and pitch information take priority over internal estimates.

---

## 4. Phase-by-phase explanation

### Phase 1: Data and baseline (Nov 6 - Nov 23)

**Aim.** Lock the dataset, prepare clean data and features, and get a naive baseline running end to end.

**Why.** Everything else depends on clean data and a number to beat. This is also the instructor's required order.

**Dataset.** Corporación Favorita retail sales from Kaggle.

**Working sample.**
- 12 stores.
- 250 items.
- August 2015 to July 2017.
- The sample was selected to retain a range of store types, cities and product families, including perishable items.

**Outputs.**
- Subsample and cleaned data in `restockai-work/interim`.
- Feature files in `restockai-work/processed`.
- EDA notebooks.
- Reusable scripts in `src/`.
- Baseline error and methodology in `notes/results.md`.

**Pitfalls and how we avoid them.**
- Data leakage: using information from the future to predict the past. We build every lag and rolling feature from past rows only.
- Random split: splitting rows randomly mixes future and past. We always split by date.
- Missing store-item dates: not every store-item combination necessarily has a row every day. Feature construction must account for the date sequence rather than assuming every previous row represents the previous day.

### Phase 2: Machine learning (Nov 25 - Nov 28)

**Aim.** Train and evaluate a global LightGBM model for retail demand forecasting.

**Why.** Gradient boosting is a strong candidate for tabular retail data and can be trained within the available Colab resources.

**Completed LightGBM configuration.**
- Feature set B, including store as a categorical feature.
- `regression_l1` objective.
- 1,500 trees.
- The LightGBM work was merged through PR #36.

**Outputs.**
- LightGBM training and evaluation in `src/lgbm.py`.
- Evaluation results in `notes/results.md`.
- Model outputs saved outside the GitHub repository.

**Pitfalls and how we avoid them.**
- Leakage and random splits: never let the model see rows after the relevant cutoff date.
- Overfitting: evaluate on later dates and report the validation and test results separately.
- Unfair comparisons: every model must use the same evaluation rows and test period when compared.

### Phase 3: Deep learning and comparison (Nov 29 - Dec 1)

**Aim.** Train and evaluate a small MLP within a fixed time budget and compare it with the baseline and LightGBM.

**Why.** The course asks us to cover deep learning. A fair comparison counts, even if deep learning loses.

**Completed work.**
- MLP configurations A, B and C were tested.
- The selected configuration was evaluated using the project's time-based data split.
- The deep learning implementation is in `src/dl.py`.
- The T13 work was merged through PR #37.

**Outputs.**
- Deep learning training script.
- Configuration and experiment records.
- Results and interpretation in `notes/results-dl.md`.
- Comparison material in `notes/results.md`.

**Pitfalls and how we avoid them.**
- Deep learning can perform worse than gradient boosting on tabular data. We report the outcome honestly.
- We keep the model and experiment configurations documented.
- We do not claim that DL is better unless the measured results support that conclusion.

### Phase 4: Model comparison and product layer (Dec 7 - Dec 10)

**Aim.** Complete the remaining model comparison, quantile forecasting, order-decision logic, explanations and application work.

**Why.** The technical models need to become understandable and useful to a store or purchasing manager.

**Main outputs.**
- XGBoost comparison.
- LightGBM quantile predictions.
- A comparison table covering the baseline, LightGBM, XGBoost and MLP.
- Order quantity recommendations.
- A simple waste and stockout simulation under stated assumptions.
- Template-based forecast explanations.
- A Streamlit application prototype.

**Important constraints.**
- The quantile task has not started yet.
- The supplied GitHub status confirms T10 PR #36 and T13 PR #37 are merged. It does not confirm Issue numbers or statuses for the remaining tasks.
- Check the current GitHub board for each remaining task Issue and assignee; do not infer Issue numbers from PR numbers.
- The Dec 10 feature freeze is strict. Optional work must not delay the final deliverables.

### Phase 5: Final deliverables (Dec 11 - Dec 15)

**Aim.** Prepare the final report, slides, code reference, WBS and submission materials.

**Why.** The technical work must be presented clearly, reproducibly and honestly.

**Outputs.**
- Final report with methodology, EDA, model comparison, testing and improvements.
- Slides and pitch preparation.
- Code reference in the required format.
- Final WBS.
- Final project submission.

**Pitfalls and how we avoid them.**
- Unsupported claims: use only verified results from the project files.
- Incomplete report sections: assign one owner per report section.
- Demo failure: prepare a backup demonstration recording.
- Late changes: keep Dec 16 as a buffer and Dec 17 for emergency fixes only.

---

## 5. Task cards

Each card is also a GitHub Issue. **If a card here differs from its Issue, the Issue wins.** The GitHub Issue is the source of truth for the task's current status, steps and assignee.

Every task is normally 1-2 days unless its scope requires otherwise.

**Owner rule:** Owner: set on the Issue.

Proposed metrics:
- **MAE:** average absolute difference between actual and predicted values.
- **WAPE:** total absolute error divided by total actual sales.
- **Pinball loss:** an error score for quantile forecasts.
- **Coverage:** the share of actual values falling inside the predicted quantile interval.
- **Interval width:** the average distance between the upper and lower quantile forecasts.

All metrics must be computed on the stated evaluation rows. Do not add results to the playbook unless they have been computed and recorded.

### T1: Repo, board and skeleton (done)

- **Goal:** Set up the GitHub repo, folder layout and board.
- **Why:** One shared workspace from day one.
- **Done when:** The repo is live, the board "ReStock AI board" exists, and the skeleton folders exist.
- **Owner:** set on the Issue.

### T2: Practice pull request

- **Goal:** Every teammate completes one small PR.
- **Why:** Everyone must be able to branch, push and open a PR before the real tasks start.
- **Steps:**
  1. Follow "Your first pull request" in section 7 (Option A is the easiest).
  2. Add a file `team/yourfirstname.md` with a few lines about you.
  3. Open the PR with `Closes #N` in the description (N = your Issue number).
  4. Comment "PR ready" on your Issue.
- **Done when:** Each teammate has one merged PR that adds their own file in `team/`.
- **If stuck:** Re-read section 7, then message Raghad with a screenshot.
- **Owner:** set on the Issue.

### T3: Dataset check and lock (done)

- **Goal:** Choose the single dataset the project uses, and name a runner-up.
- **Why:** Everything after this task waits for it.
- **Steps:**
  1. For each candidate (Corporación Favorita, Rossmann, M5 Forecasting), check these rules, all must pass: daily sales per store and per product or family; at least 1 year of dates; a promotion or price column; at least 10 stores; small enough for Colab after subsampling; Kaggle rules allow use. Holidays are not required because they can be generated.
  2. If more than one passes, use these tie-breakers in order: fewer files to join, perishable flag or grocery items, explicit promotion column, more public Kaggle notebooks, smaller size.
  3. Write the pass/fail table in `notes/dataset-check.md`.
  4. Name the chosen dataset and one runner-up.
- **Done when:** `notes/dataset-check.md` has a pass/fail table for each candidate, one chosen dataset and one runner-up; the PR is reviewed and merged.
- **If stuck:** Read the dataset's Kaggle page for its columns. If a teammate finds another dataset, tell Raghad before checking it.
- **Owner:** set on the Issue.

### T4: Subsample and save to Drive (done)

- **Goal:** Make a small version of the locked dataset that runs on Colab.
- **Why:** The full data may exceed available resources and slows every experiment.
- **Steps:**
  1. Before starting, Raghad has already downloaded the locked dataset (Corporación Favorita) into `restockai-raw`. Only Raghad writes there. The team only reads from it.
  2. Use a script in `src/` to read the large training file in chunks and select the working sample.
  3. The final working sample contains 12 stores and 250 items, covering August 2015 to July 2017.
  4. Save the result in `restockai-work/interim` with a versioned name.
  5. Use the paths in `src/config.py`.
  6. Add one row to `DATA.md`.
- **Done when:** The subsample is saved in `restockai-work/interim` with a versioned name, created by a script in `src/`, and logged in `DATA.md`.
- **If stuck:** Check that Drive is mounted in Colab and that you can see `restockai-raw`.
- **Owner:** set on the Issue.

### T5: EDA of sales

- **Goal:** Understand how sales behave over time.
- **Why:** The patterns we find decide which features we build.
- **Steps:**
  1. Load the subsample in a notebook (one owner per notebook).
  2. Plot total sales over time and the weekly pattern.
  3. Compute the share of zero-sales days.
  4. List the top and bottom items.
  5. Write findings in plain words.
- **Done when:** The EDA notebook shows the sales trend, weekly pattern, zero-sales share, top and bottom items, plus written findings.
- **If stuck:** Start with `groupby('date')['sales'].sum()` and plot it.
- **Owner:** set on the Issue.

### T6: EDA of promotions and holidays

- **Goal:** Measure how promotions and holidays relate to sales.
- **Why:** It tells us whether these columns are useful as features.
- **Steps:**
  1. Compare average sales on promotion days vs non-promotion days.
  2. Compare holidays vs regular days.
  3. Check whether the effect differs by product family.
  4. Write findings in plain words.
- **Done when:** The EDA notebook shows how promotions and holidays relate to sales, plus written findings.
- **If stuck:** Join the holiday table to sales on the date column.
- **Owner:** set on the Issue.

### T7: Cleaning step (done)

- **Goal:** Build one small, repeatable cleaning step.
- **Why:** Bad rows silently ruin features and forecasts.
- **Steps:**
  1. Use `src/clean.py`.
  2. Fix date formats and remove duplicate store-item-date rows.
  3. Quarantine impossible rows instead of silently deleting them.
  4. Print and log row counts before and after.
  5. Save the cleaned file, versioned, in `restockai-work/interim`, and log it in `DATA.md`.
- **Done when:** `src/clean.py` fixes dates, removes duplicates, quarantines impossible rows and logs row counts before and after; the cleaned file is versioned and in `DATA.md`.
- **If stuck:** Use a boolean filter such as `df[df['sales'] < 0]` to find the rows to quarantine.
- **Owner:** set on the Issue.

### T8: Features v1 (done)

- **Goal:** Build the input columns for the models.
- **Why:** Past sales are strong predictors of future sales.
- **Steps:**
  1. Use `src/features.py`.
  2. Add lag features (lags 1, 7, 14).
  3. Add rolling means over past windows (7 and 28 days).
  4. Add calendar features (day of week, month), plus promotion and holiday flags.
  5. Save the feature table, versioned, in `restockai-work/processed`, and log it in `DATA.md`.
- **Pitfall:** Leakage. A rolling mean must skip today's row, otherwise today's sales leak into the feature.
- **Done when:** `src/features.py` builds lags, rolling means and calendar features using only past data; the feature file is versioned and in `DATA.md`.
- **If stuck:** Build lags and rolling means by date from days up to t-1. A plain shift(1) then rolling is wrong when days are missing. Check that there are no duplicate store-item-date rows after merges, and test one store-item by hand.
- **Owner:** set on the Issue.

### T9: Time split, metric and naive baseline (phase close, done)

- **Goal:** Fix the evaluation rules and get the first real number.
- **Why:** Every later model must be compared fairly with this baseline.
- **Time split:**
  - Fit: through 2017-03-05.
  - Validation: 2017-03-06 to 2017-04-30.
  - Test: 2017-05-01 to 2017-07-31.
- **Steps:**
  1. Use the metric functions in `src/metrics.py`.
  2. Use the fixed chronological cutoff dates above.
  3. Build the naive baseline: tomorrow's forecast = sales 7 days earlier.
  4. Save the real error number and how it was computed in `notes/results.md`.
  5. Record the evaluation row rules.
  6. Complete the phase-close steps in section 7.
- **Rule:** Score the baseline and every later model on the same rows. Rows with no value 7 days earlier are handled by one stated rule, written in `notes/results.md`.
- **Done when:** The time split uses fixed dates, the metrics are in `src/metrics.py`, the naive baseline runs end to end, and its real error is saved in `notes/results.md`.
- **If stuck:** Check that the baseline compares day t with day t-7 for the same store and item.
- **Owner:** set on the Issue.

### T10: LightGBM (done, PR #36 merged)

- **Goal:** Train one global LightGBM model for point forecasts.
- **Why:** This is the main candidate model for the project.
- **Completed configuration:**
  - Feature set B, including store as a categorical feature.
  - `regression_l1` objective.
  - 1,500 trees.
- **Steps completed:**
  1. Train using the T8 feature table and the fit block.
  2. Validate on the later validation block.
  3. Evaluate on the test block.
  4. Compare with the baseline using the same evaluation rules.
- **Files:** `src/lgbm.py`, with supporting configuration and evaluation files in `src/`.
- **Done when:** LightGBM trains on the fit block, is evaluated on the later blocks with the same metrics, and its results are recorded in `notes/results.md`.
- **Status:** Completed and merged through PR #36.
- **Owner:** set on the Issue.

### T11: LightGBM quantile forecasts (not started)

- **Goal:** Produce low, middle and high demand forecasts.
- **Why:** A forecast range lets a manager balance waste against stockouts.
- **Status:** Not started. Check the current GitHub board for the Issue number and assignee.
- **Steps:**
  1. Use the existing T10 LightGBM point model as q50. Because T10 uses `regression_l1`, q50 is a median approximation, not a separately fitted alpha=0.5 quantile model.
  2. Train q10 and q90 LightGBM models using quantile objectives with alpha 0.1 and 0.9 on the fit rows.
  3. Use the same feature set and missing-value handling as T10.
  4. Select the tree count for each quantile model using validation results only.
  5. For test predictions, refit q10 and q90 on fit + validation rows, keeping the corresponding tree count fixed at the value selected on validation, following the T10 refit procedure.
  6. Generate validation predictions from the fit-trained models and test predictions from the refitted models.
  7. Count quantile crossings before sorting:
     - q10 > q50
     - q50 > q90
  8. Sort the three predictions per row to correct their order. Sorting fixes order, not calibration.
  9. Clip negative predictions to zero.
  10. Save the resulting table as `lgbm_quantiles_v1.parquet`.
  11. Use this output schema: `date`, `store_nbr`, `item_nbr`, `family`, `perishable`, `q10`, `q50`, `q90`.
  12. Save the trained q10 and q90 model files to Google Drive, not GitHub.
  13. Evaluate pinball loss for the quantiles.
  14. Calculate q10-q90 interval coverage and interval width on validation and test.
  15. Record the results and the number of crossings before correction in the project notes.
  16. Add a five-row example of the output schema to `notes/`, using actual output rows rather than invented values.
- **Checks:**
  - q10 should be the lower forecast and q90 the upper forecast after sorting.
  - Report the crossing count before sorting. Sorting does not establish calibration.
  - Report coverage even if it is outside the expected range.
  - A q10-q90 coverage around 75-85% is a reference target for review, not a pass/fail threshold or a result to assume.
- **Done when:** The quantile table and five-row example are saved, q10/q90 models are saved to Drive, crossings are counted and corrected, and pinball loss, coverage and interval width are reported for validation and test.
- **Owner:** set on the Issue.

### T12: Walk-forward backtest (closed due to time)

- **Goal:** Test models over several future blocks rather than relying on a single test window.
- **Why:** One test block can be unusually easy or difficult.
- **Original plan:**
  1. Over the last 3 months, repeat: train on the past, predict the next block, move forward.
  2. Run the baseline and ML models in the same loop.
  3. Average the metrics and save a comparison table in `notes/results.md`.
- **Decision:** Closed due to time constraints. The project will use the fixed chronological fit, validation and test split from T9.
- **Documentation requirement:** State clearly in the report that the evaluation uses one chronological test window and that a walk-forward backtest was not completed.
- **Done when:** The limitation is documented and the team does not present a walk-forward evaluation as completed.
- **Owner:** set on the Issue.

### T13: Deep learning model with a time budget (done, PR #37 merged)

- **Goal:** Train a small MLP or LSTM within a fixed time.
- **Why:** The course asks for DL, and we must compare it fairly.
- **Completed work:**
  - MLP configurations A, B and C were tested.
  - The selected configuration was evaluated using the project's time-based split.
  - The implementation is in `src/dl.py`.
- **Steps completed:**
  1. Set a time budget.
  2. Build and train a small MLP.
  3. Use the same split and features as the ML models.
  4. Evaluate with the same metrics.
  5. Record the configuration and results.
- **Rule:** Follow the section order of Tutorial_01 (read, look, prepare, build, hyperparameters, train, history plot, test) but validate on a later time period, never `validation_split`. Verify `lr` vs `learning_rate` in Colab.
- **Done when:** One small MLP is trained and evaluated on the same split and metrics as ML, with its results recorded.
- **Status:** Completed and merged through PR #37.
- **Owner:** set on the Issue.

### T14: Model comparison and ML/DL phase close

- **Goal:** Compare the baseline, LightGBM, XGBoost and MLP honestly.
- **Why:** This is the main result of the technical work.
- **Steps:**
  1. Collect the real numbers from `notes/results.md` and `notes/results-dl.md`.
  2. Ensure the comparison uses the same test rows and test period.
  3. Compare the baseline, LightGBM, XGBoost and MLP.
  4. Include the selected metric(s), training time and model complexity where available.
  5. For the selected MLP configuration, report the mean and standard deviation across the 3 seeds run in T18.
  6. Write a short, honest conclusion.
  7. Complete the phase-close steps in section 7.
- **Evaluation rule:** The test period is a reused test holdout: more than one model (including LightGBM and the MLP) has already been scored on it. Freeze model and policy choices using validation only. This is not a fresh final estimate. Never choose the best seed or configuration by test performance.
- **Important:** If a model's result is still subject to a pending experiment, label the conclusion as provisional. Do not present a provisional ranking as final. Report the 3-seed mean and standard deviation, not the best seed.
- **Done when:** The comparison table and written conclusion are in `notes/results.md`; the MLP 3-seed mean and standard deviation are reported; and phase-close steps are complete.
- **If stuck:** Describe trade-offs between accuracy, speed and complexity. A fair loss for DL still counts.
- **Owner:** set on the Issue.

### T15: Action Plan (done)

- **Goal:** Fill the 11 fields of the official Action Plan template from the brief.
- **Why:** The Action Plan is an official capstone deliverable.
- **Done when:** The Word file is completed and submitted through the required Slack channel and by email to `support@imtiaz-me.com`.
- **Status:** Submitted Dec 5.
- **Owner:** set on the Issue.

### T16: WBS v1

- **Goal:** Fill the official WBS Excel from the board.
- **Why:** The Action Plan refers to it, and it is an official project deliverable.
- **Steps:**
  1. Use the official WBS template.
  2. Reflect the tasks, owners, dates and statuses from the GitHub board.
  3. Save `WBS_v1.xlsx` in the shared Drive.
  4. Log the file in `DATA.md`.
- **Rule:** Only the leader edits the official WBS file.
- **Done when:** `WBS_v1.xlsx` is in Drive and logged in `DATA.md`.
- **Owner:** set on the Issue.

### T17: XGBoost comparison

- **Goal:** Train and evaluate an XGBoost model for comparison with LightGBM.
- **Why:** We need another ML model to support the final model comparison.
- **Steps:**
  1. Use the same feature set and chronological split as the LightGBM experiment.
  2. Use the same eligible evaluation rows as the other models.
  3. Use the same scoring functions and metric definitions.
  4. Evaluate on the same test rows as the other models. The current comparison target is 232,327 test rows; verify the final row alignment before reporting.
  5. Report count-family WAPE using the same calculation rules as the other models.
  6. Select settings using validation data only.
  7. Save the training and evaluation code in the planned `src/xgb.py`.
  8. Save the results in the project notes.
  9. Add the output files and their locations to `DATA.md`.
- **Rule:** Do not tune against the test set. Do not compare models on different rows.
- **Done when:** XGBoost has been trained, evaluated on the aligned test rows, compared with the other models and documented.
- **Owner:** set on the Issue.

### T18: MLP tuning

- **Goal:** Run a controlled set of MLP experiments and determine whether a better configuration is worth keeping.
- **Why:** The initial MLP results should be interpreted fairly, and the team should check whether configuration changes improve performance.
- **Steps:**
  1. Smoke-test `src/dl.py` on the current `main` branch before changing it.
  2. Add 4-6 configurations varying selected parameters such as width, depth, dropout and learning rate.
  3. Investigate the weaker configuration B and record what was changed.
  4. Select the best configuration using validation results only.
  5. Run the selected configuration with 3 seeds.
  6. Report the mean and standard deviation across those 3 seeds. Do not select or report the best seed as the result.
  7. Save the updated experiment results as a new version, without overwriting the original v1 results.
  8. Record every configuration, including failed or interrupted runs.
  9. Update `notes/results-dl.md`.
- **Rule:** Keep the original v1 files unchanged. Select configurations using validation only. Never choose the best seed or configuration using test performance.
- **Done when:** The configurations and outcomes are documented, the selected configuration has the required repeated runs, its mean and standard deviation are reported, and the updated results are saved.
- **Owner:** set on the Issue.

### T19: Decision layer and template explanation

- **Goal:** Convert forecast quantiles into a suggested order quantity and provide a simple explanation.
- **Why:** A forecast becomes useful when a manager can understand what to order and why.
- **Steps:**
  1. Use the quantile forecasts from T11 once they are available. The input/output schema is `date`, `store_nbr`, `item_nbr`, `family`, `perishable`, `q10`, `q50`, `q90`.
  2. Define the quantile-selection rule:
     - A lower quantile can be selected for perishable items where excess stock creates more waste.
     - A higher quantile can be selected when avoiding stockouts is more important.
  3. Choose the quantile policy using validation results only, then report its performance on test. Quantile rules are configurable illustrative policies, not optimality claims.
  4. Accept stock on hand as an input.
  5. Calculate the suggested order quantity:

     `order_quantity = max(0, selected_quantile - stock_on_hand)`

  6. State the timing assumptions: the order is placed after today's sales, arrives the next morning, stock on hand is the end-of-day count, and incoming orders are ignored.
  7. Keep the rule explicit and configurable rather than hiding it inside the model.
  8. Build a simple waste and stockout simulation under clearly stated assumptions. Give it the exact title **"illustrative scenario simulation based on observed sales"**.
  9. State that sales are used as a demand proxy, the simulation has no stock carry-over, and its results are not an estimate of real savings.
  10. Compare the decision rule with a simple order-last-week-sales baseline.
  11. Create a template-based explanation that includes the forecast range and the main available model drivers.
  12. Keep the explanation grounded in actual numeric forecast and model outputs.
  13. Save one promotion-scenario table by predicting with `onpromotion` forced to 0 and to 1, and include a `promo_scenario` column identifying the scenario. Use the same output schema, with `promo_scenario` added.
  14. Add a five-row example of the quantile output schema to `notes/`, using actual output rows rather than invented values.
  15. Document the logic, assumptions and results.
- **Dependency:** Use a temporary stub only while T11 is not merged. Replace it with the actual quantile output when available.
- **Rule:** The decision layer must not invent stock levels, demand or savings. Simulation results must be labelled as simulated. Promotion scenarios are model estimates, not measured promotion effects.
- **Done when:** The order rule, simulation, template explanation, promotion-scenario table and five-row schema example work with the forecast outputs and are documented.
- **Owner:** set on the Issue.

### T20: Streamlit application

- **Goal:** Build a small application that demonstrates the ReStock AI workflow.
- **Why:** A simple interface makes the forecast and order recommendation easier to understand.
- **Instructor suggestion:** Mr. Mrad suggested Replit as an option for the application.
- **Deployment status:** Replit free-plan availability and suitability have not yet been verified. Streamlit Community Cloud is the fallback option, also unverified.
- **Main views:**
  - **Tomorrow's Orders:** display forecast and suggested order quantities.
  - **What-If:** allow a user to explore the effect of changing selected inputs.
- **Steps:**
  1. Build the application with Streamlit in the planned `app/streamlit_app.py`.
  2. Read the precomputed quantile table using this schema: `date`, `store_nbr`, `item_nbr`, `family`, `perishable`, `q10`, `q50`, `q90`.
  3. Generate predictions for two scenarios by forcing `onpromotion` to 0 and to 1 while keeping the other inputs unchanged.
  4. Save one scenario table with a `promo_scenario` column identifying whether `onpromotion` was forced to 0 or 1. Its columns are the quantile output schema plus `promo_scenario`.
  5. Include a five-row example of the quantile output schema in `notes/`, using actual output rows rather than invented values.
  6. Use the available decision-layer outputs.
  7. Keep model training outside the hosted application.
  8. Do not upload raw Kaggle data to the application.
  9. Use a tiny fake sample for development and demonstration in the repository. Do not commit the real forecast table.
  10. Check the Replit free plan and its resource and deployment limits before relying on it.
  11. Verify Kaggle dataset redistribution conditions before uploading any real forecast table. After the licence check, upload the real table to Replit manually; never commit it to GitHub.
  12. Test the actual deployment before Dec 13. If the deployment cannot be tested successfully, document the limitation and prepare the backup demo.
  13. Document the chosen deployment approach and any limitations.
- **Rule:** The app should read precomputed outputs. Do not depend on training a model inside the deployment environment. State in the app and final report that promotion scenarios are model estimates, not measured promotion effects.
- **Done when:** The application demonstrates Tomorrow's Orders and What-If using the prepared forecast outputs, the promotion-scenario table and five-row schema example are available, and the deployment has been tested before Dec 13 or its limitation is clearly documented.
- **Owner:** set on the Issue.

### T21: Optional LLM explanation

- **Goal:** Explore an optional LLM-generated explanation using structured model outputs.
- **Why:** A language model may make forecast explanations easier to read, but it must not change or invent the numerical recommendation.
- **Status:** Optional and unassigned until T19 and T20 work.
- **Steps:**
  1. Only begin after the decision layer and application are working.
  2. Provide the LLM only with structured forecast values, order quantities and approved model-driver information.
  3. Require structured output only, following a defined output schema. Do not accept unrestricted free-form output.
  4. Do not provide raw training data or ask the LLM to calculate the forecast.
  5. Add a numerical validator that compares every output number with the supplied structured values after normalising rounding.
  6. Do not allow causal claims or explanations beyond the supplied model drivers.
  7. If validation fails or the output contains unsupported claims, use the template explanation from T19.
  8. If an API key is required, store it in Replit Secrets or the equivalent deployment secret manager. Never commit it to GitHub.
  9. Keep the template explanation as the reliable fallback.
- **Rule:** This task is cut first if the team is running late. It must not delay the report, slides, app or submission.
- **Done when:** An optional explanation works with numerical validation and a template fallback, or the task is explicitly dropped.
- **Owner:** set on the Issue.

### T22: Slides and pitch preparation

- **Goal:** Prepare the final presentation using the official course PowerPoint template.
- **Why:** The team must explain the problem, approach, results and product clearly within the pitch time.
- **Steps:**
  1. Use the official course PowerPoint template.
  2. Prepare the first complete draft by Dec 11.
  3. Cover the problem, dataset, preprocessing, EDA, modeling, evaluation, product and limitations.
  4. Use only verified results from the project files.
  5. Identify the presenters and assign speaking sections.
  6. Keep the pitch within the required 5-minute duration.
  7. Prepare for the official rehearsal on Dec 13 at 6:45pm Amman.
  8. Prepare a backup demo video in case the live application fails.
  9. Update the slides after rehearsal feedback.
- **Done when:** The slides are complete, reviewed, consistent with the report and ready for the final pitch.
- **Owner:** set on the Issue.

### T23: Final report

- **Goal:** Complete the final capstone report.
- **Why:** The report must document the project methodology, implementation, evaluation and limitations.
- **Steps:**
  1. Use the official report structure and template.
  2. Assign one owner per report section on Dec 10.
  3. Cover the required sections, including:
     - Data acquisition.
     - Data preprocessing.
     - EDA.
     - Modeling.
     - Testing and improvements.
  4. Use the existing project notes and results files as the source of truth.
  5. Include relevant EDA visuals.
  6. Include the model comparison table and explain the evaluation method.
  7. Add a clear "What did not work" discussion.
  8. Document limitations, assumptions and unfinished work.
  9. Include the repository link.
  10. Review the report for consistency with the slides and actual code.
- **Rule:** One owner per report section. Section owners are assigned on Dec 10. Do not assign multiple people as the final owner of the same section.
- **Done when:** All required sections are complete, reviewed and consistent with the project's verified work.
- **Owner:** set on the Issue.

### T24: Code reference

- **Goal:** Prepare the code reference required for the final submission.
- **Why:** The submitted project should be understandable and traceable to its implementation.
- **Steps:**
  1. Confirm the required code-reference format with the SIC support team.
  2. Identify the scripts and files that belong in the reference.
  3. Explain the purpose of each relevant file.
  4. Include the execution order and important dependencies where required.
  5. Check that the reference matches the final repository.
- **Rule:** Do not assume a required format before confirming it with the support team.
- **Done when:** The required format is confirmed and the code reference is complete.
- **Owner:** set on the Issue.

### T25: Final WBS

- **Goal:** Update the official WBS to reflect the final project status.
- **Why:** The WBS is an official project deliverable and must match the work completed.
- **Steps:**
  1. Review the GitHub board and completed deliverables.
  2. Update task statuses, dates and dependencies.
  3. Check consistency with the final report and submission materials.
  4. Save the final WBS in the shared Drive.
  5. Log the file in `DATA.md`.
- **Rule:** Only the leader edits the official WBS.
- **Done when:** The final WBS is complete, saved in Drive and logged in `DATA.md`.
- **Owner:** set on the Issue.

### T26: Final submission

- **Goal:** Submit the final capstone deliverables through the official channels.
- **Why:** The project must be submitted before the official deadline.
- **Team target:** Dec 15.
- **Official deadline:** Dec 17, 11pm Amman.
- **Steps:**
  1. Check the final report.
  2. Check the final slides.
  3. Check the code reference.
  4. Check the WBS.
  5. Check repository access and links.
  6. Confirm that all required files are present and open correctly.
  7. Submit through the required Slack channel.
  8. Send the required email to `support@imtiaz-me.com`.
  9. Keep proof of submission.
- **Rule:** Dec 15 is the team's submission target. Dec 16 is a buffer. Dec 17 is reserved for emergency fixes before 11pm Amman.
- **Done when:** All required deliverables are submitted through the official channels and submission is confirmed.
- **Owner:** set on the Issue.

---

## 6. How tasks are assigned

- Raghad assigns each task by availability, project needs and learning goals.
- Work can be done in pairs, with pairs rotating between phases where practical.
- The owner of a task is the assignee on its GitHub Issue.
- Every task card in this Playbook uses the same ownership rule: **Owner: set on the Issue.**
- The Issue is the source of truth. If a task card here differs from its Issue, the Issue wins.
- The task assignee is responsible for keeping the Issue updated and coordinating the work.
- Every PR needs one approval from someone who is not the author.
- Raghad reviews unless she says otherwise.
- Raghad may merge her own docs-only PR with the bypass option when no reviewer is available, never on teammates' PRs.

---

## 7. GitHub guide and rules

`CONTRIBUTING.md` is the rule book. If this section ever differs from it, `CONTRIBUTING.md` wins.

### Words you need

- **Repository (repo):** the project folder on GitHub, with its full history.
- **Branch:** your own safe copy of the project where you make changes.
- **Commit:** a saved set of changes with a short message.
- **Pull request (PR):** a request to merge your branch into `main`, so someone can check it first.
- **Issue:** one task card on GitHub, with Goal, Steps and "Done when".
- **Board:** the "ReStock AI board" with columns To do, In progress, Review, Done.

### Rules

- `main` is protected: no direct pushes. Every change, including docs, goes through a branch and a PR.
- Branch name: `firstname/t03-short-name`, all lowercase (example: `zahraa/t05-eda-sales`).
- One short branch and one PR per task.
- Every PR needs one approval from someone who is not the author. Raghad reviews unless she says otherwise.
- The PR description says `Closes #N` so the Issue closes when the PR is merged.
- The owner moves their own card: In progress when starting, Review when the PR is open. Then comment "PR ready" on the Issue.
- Shared data files: one writer per file, a version in the file name (for example `sales_clean_v1.parquet`), and one row in `DATA.md` (name, folder, owner, script, date).
- Notebooks: one owner per notebook, outputs cleared before commit. Reusable code goes in `src/*.py`.
- Every training script saves its outputs to Drive at the end of each step (Colab can disconnect).
- Never commit data, models or keys. Never put Drive links in the repo.

### Task life cycle

```text
Issue created -> To do -> In progress -> PR opened -> Review -> Merged -> Done
```

### Your first pull request

**Option A (easiest, no installs, in the browser)**

1. Open the repo on github.com.
2. Click Add file, then Create new file.
3. Name it `team/yourfirstname.md` and write a few lines.
4. Click Commit changes. Choose "Create a new branch for this commit and start a pull request".
5. In the branch-name box, replace the default name with `yourfirstname/t02-practice`.
6. Click Propose changes, then in the description write `Closes #N` (your Issue number) and click Create pull request.
7. Ask one teammate to review. After approval, click Merge pull request, then Delete branch.

**Option B (Git commands; needs Git installed, or a token in Colab)**

```bash
git clone https://github.com/raghad612/sic-project-restockai.git
cd sic-project-restockai
git checkout -b yourfirstname/t02-practice
# create team/yourfirstname.md
git add team/yourfirstname.md
git commit -m "Add team/yourfirstname.md"
git push -u origin yourfirstname/t02-practice
# then open the pull request on github.com
git checkout main && git pull
```

### Closing steps for every task

1. List the files you changed and write a clear commit message.
2. Open the PR with `Closes #N` and ask for one review.
3. Add a row to `DATA.md` if you created a shared data file.
4. Add an entry to `PROGRESS.md` (done, decisions, open issues). It gets one extra line: "For report section X.X: ..." (2.1 Data Acquisition, 3.1 Data Preprocessing, 3.2 EDA, 3.3 Modeling, 3.5 Testing and Improvements).
5. After the merge, check that the Issue is closed and the card is in Done. If not, move it yourself.

### Extra steps for phase-close tasks (T9 and T14)

1. Update the Status line in `README.md`. Change "How it works" only if the scope changed.
2. Save the real numbers (metrics, comparison table, how they were computed) in `notes/results.md`. Never claim results that were not computed.
3. Check that every shared file from the phase is logged in `DATA.md`.
4. Close finished Issues and create the next phase's Issues.
5. Update `CONTRIBUTING.md` only if a team rule changed.
6. Re-check the phase gate and say whether it passed.

**T20 note:** T20 is not a phase-close task. Complete the normal closing steps above, then update the Status line in `README.md` to reflect the app and deployment status. Change "How it works" only if the scope changed.

---

## 8. Repo and Drive structure

### GitHub repo

```text
sic-project-restockai/
  README.md          project description only
  PLAYBOOK.md        this file
  CONTRIBUTING.md    team rules
  PROGRESS.md        log of what is done
  DATA.md            log of shared data files
  TEAM.md            team list
  notes/
    dataset-check.md
    results.md
    results-dl.md
  team/              one practice file per teammate
  src/
    config.py
    subsample.py
    small_tables.py
    clean.py
    features.py
    split.py
    metrics.py
    baseline.py
    evaluate.py
    lgbm.py
    dl.py
    xgb.py             planned
    quantiles.py       planned
    decision.py        planned
  app/                 planned
    streamlit_app.py   planned
    tiny fake sample   planned; development/demo data only
  notebooks/           exploration only, outputs cleared
  requirements.txt
```

**Planned application:** `app/streamlit_app.py` and a tiny fake sample are planned; they are not confirmed as existing files. The real forecast table is uploaded to Replit manually only after the Kaggle licence check and is never committed to GitHub.

The files and folders marked `planned` are not confirmed as existing. They should be added only when the corresponding task is implemented.

### Shared Google Drive

```text
restockai-raw/       original Kaggle files (read-only for the team; only Raghad writes)
restockai-work/
  interim/           subsample (T4) and cleaned data (T7)
  processed/         feature tables and train/validation/test splits
  outputs/           predictions, metrics and trained models
                     WBS_v1.xlsx (Drive only, never committed, only the leader edits, logged in DATA.md)
```

Paths live in `src/config.py`. Never hardcode personal paths.

**Repository rule:** Data files, trained models and private credentials do not belong in GitHub. Shared data files and outputs are stored in the appropriate Drive folders and recorded in `DATA.md`.

---

## 9. Team routine

- Weekly 20-minute sync: what is done, what is next, what is blocked.
- A short status message to the team after each sync.
- Weekly: the leader updates the WBS every weekend from the board; it is on the sync agenda. Phase close updates the WBS statuses.
- A card that stays In progress for more than 3 days gets flagged, and we help.
- Raghad resends GitHub invites that are older than 5 days.
- Keep every Issue current: assignee set, card in the right column, comments answered.
- Every training script saves its outputs to Drive at the end of each step (Colab can disconnect).
- Before starting a task, check its dependencies and the latest `PROGRESS.md`.
- Before opening a PR, check that the code and documentation reflect the actual work completed.
- If a task is blocked, comment on the Issue and tell Raghad rather than silently waiting.

---

## 10. Scope and out-of-scope items

### Current scope

The remaining project scope is limited to the work needed for the final capstone deliverables:

- XGBoost model comparison.
- LightGBM quantile forecasts.
- Order-decision layer.
- Waste and stockout simulation under stated assumptions.
- Template-based forecast explanations.
- Optional LLM-generated explanation, only if time allows and after the core product work is complete.
- Streamlit application with Tomorrow's Orders and What-If views.
- Final report.
- Final slides and pitch preparation.
- Code reference.
- Final WBS and submission.

### Application deployment

Mr. Mrad suggested Replit for the application.

- Replit free-plan availability and suitability are not verified.
- Streamlit Community Cloud is the fallback option, but its availability and suitability are also not verified.
- The team must check the deployment options before committing to one.
- The application should use precomputed forecasts rather than train models in the deployment environment.
- Kaggle data redistribution conditions must be checked before publishing data-derived files.

### Out of scope

The following items are not part of the current project scope:

- Slack alerts.
- Slow-mover detection.
- Ask-your-data chatbot.
- Real-time ingestion.
- Demand-shock detection.

Do not add these items during the final phase.

The Dec 10 feature freeze applies. Any proposed addition after the freeze requires another task to be removed first and approval from Raghad.

---

## 11. Known limitations

- **Geographic transferability:** The data comes from Ecuador, not Lebanon. The method may transfer, but the numerical results do not describe Lebanese shops.
- **Sales is not the same as demand:** An empty shelf can record zero sales, so true demand may be higher than observed sales.
- **Stockout information:** The dataset does not directly provide a complete record of unmet demand. Forecasts are based on observed sales.
- **Simulation assumptions:** Any waste or stockout numbers produced by the decision layer are simulation results under stated assumptions, not measured outcomes from real shops.
- **One test window:** The project uses one chronological test window. The planned walk-forward backtest was closed due to time constraints and was not completed.
- **Evaluation freshness:** The test period (2017-05-01 to 2017-07-31) is a reused test holdout: both LightGBM and the MLP have already been scored on it, so more than one model has been evaluated. It is not a fresh final estimate or an untouched test set. Freeze all model, configuration and quantile-policy choices using validation only. Report every model evaluated on the test holdout, and never choose the best configuration or seed using test performance.
- **Model comparison:** Models must be compared on the same rows and the same test period. If row alignment differs, the comparison must be corrected or the difference explicitly documented.
- **Quantile forecasts:** Quantile crossing can occur. The project checks and counts crossings before correcting their order. Coverage and interval width must be reported rather than assumed.
- **Deployment:** Replit free-plan suitability has not been verified. Streamlit Community Cloud is an unverified fallback.
- **LLM explanations:** An LLM may produce incorrect numbers or unsupported statements. It is optional and must use structured outputs with numerical validation and a template fallback.
- **External validity:** Results on this working sample do not establish performance across all stores, products or retail markets.

The final report must distinguish measured results, simulation results, assumptions and limitations.

---

## 12. Glossary

- **EDA (exploratory data analysis):** looking at the data with summaries and plots to understand it.
- **Feature:** an input column the model uses.
- **Lag:** the value from an earlier day, for example sales 7 days ago.
- **Rolling mean:** an average calculated over a previous time window.
- **Leakage:** accidentally using future information, which makes results look better than they are.
- **Time split:** train on earlier dates, validate on later dates, and test on the latest dates.
- **Fit set:** the data used to train the model.
- **Validation set:** later data used to compare configurations and select settings.
- **Test set:** the final evaluation period used to report model performance.
- **Baseline:** a simple model used as a reference. Here, tomorrow's forecast is sales from 7 days earlier.
- **LightGBM:** a gradient-boosting library used for machine learning on tabular data.
- **XGBoost:** another gradient-boosting library used for model comparison.
- **MLP (multi-layer perceptron):** a neural network made of fully connected layers.
- **Quantile:** a point in the forecast distribution. For example, q10 is a lower forecast, q50 is the median forecast, and q90 is an upper forecast.
- **Quantile crossing:** when quantile predictions appear in the wrong order, such as q10 being greater than q50.
- **Pinball loss:** an error measure used to evaluate quantile forecasts.
- **Coverage:** the share of actual values that fall between the lower and upper forecast quantiles.
- **Interval width:** the distance between the upper and lower forecast quantiles.
- **MAE (mean absolute error):** the average absolute difference between actual and predicted values.
- **WAPE (weighted absolute percentage error):** total absolute error divided by total actual values, expressed as a percentage.
- **Decision layer:** the logic that converts forecasts and stock information into a suggested order quantity.
- **Stock on hand:** the quantity currently available in the store.
- **Perishable item:** a product that can spoil or lose value over time.
- **Simulation:** a controlled calculation using assumptions, not a measurement from a real store.
- **PR (pull request):** a request to merge your branch after someone checks it.
- **Branch:** your own safe copy of the project.
- **Issue:** one task card on GitHub.
- **Replit:** a platform suggested for hosting or running the application; suitability of the free plan must be verified.
- **Streamlit:** a Python framework used to build the application interface.

---

## 13. FAQ

**What do I do first?**

Do T2: add your file in `team/` through a pull request (section 7, Option A).

**What if I break something?**

You cannot break `main`. Direct pushes are blocked and your work lives on your own branch. Message Raghad with a screenshot.

**Where do data files go?**

In the shared Drive folders, never in GitHub. Paths are in `src/config.py`.

**Can I experiment in a notebook?**

Yes. But reusable code (cleaning, metrics, models) must move into `src/*.py`.

**What if my task is blocked by another task?**

Comment on your Issue and tell Raghad. She can re-pair or re-order tasks.

**What if LightGBM and deep learning disagree?**

We report both honestly in `notes/results.md` and `notes/results-dl.md`. If LightGBM is better or faster, it can remain the main model. The conclusion must follow the measured results.

**What if XGBoost is better than LightGBM?**

Report the comparison honestly using the same test rows and metrics. The final model choice should be based on measured performance and practical considerations, not preference.

**What if the quantile models produce crossing forecasts?**

Count the crossings before correction, sort the three quantile values per row, and report the crossing count and evaluation results.

**What if T11 is not ready when the decision layer starts?**

Use a clearly labelled temporary stub for development. Replace it with the actual quantile output when T11 is complete. Do not present stub results as model results.

**What if Replit does not support the app on its free plan?**

Check whether Streamlit Community Cloud is suitable as a fallback. Both options must be verified before the team relies on them.

**What if the app fails during the pitch?**

Use the backup demo video and explain the application using the prepared slides.

**What if we cannot finish the optional LLM explanation?**

Drop it. The template-based explanation is the fallback, and the optional LLM must never delay the core deliverables.

**Who reviews my PR?**

Every PR needs one approval from someone who is not the author. Raghad reviews unless she says otherwise. Raghad may merge her own docs-only PR with the bypass option when no reviewer is available, never on teammates' PRs.

**Where do I find the latest task instructions?**

Check the GitHub Issue first. The Issue is the source of truth if its instructions differ from this Playbook.

---

## 14. Version history

| Version | Date | What changed |
|---|---|---|
| v1 | Nov 10, 2026 | First release |
| v1.1 | Nov 12, 2026 | T4 step 1 and 2 updated after the raw data download |
| v1.2 | Nov 22, 2026 | Official dates, 3-day buffer, T8 snippet fix, T15 and T16, WBS rules |
| v1.3 | Dec 7, 2026 | Updated project overview, pipeline and timeline; recorded completed Phase 1-3 work; added Phase 4 and Phase 5 targets; updated T9 split and T10/T13 status; revised T12 and T14; added T17-T26; updated phase-close tasks; corrected repository structure; documented the single-test-window limitation; added metric definitions; clarified deployment and final-deliverable scope |
| v1.4 | Dec 7, 2026 | Clarified quantile fit/refit procedure and q50 median approximation; added Drive model saves and five-row schema examples; added promotion scenario table and disclaimer; specified simulation and order-timing assumptions; documented reused test holdout and 3-seed reporting; corrected phase-close tasks; added planned app folder and deployment test deadline; tightened optional LLM output constraints |
