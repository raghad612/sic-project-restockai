# T21 explanations (Issue #50)

Real data and the explained table stay in Drive (restockai-work/outputs), not in this repo.

## Stage 1: template explanations (Nour)

- Code: `src/explain.py`; tests: `tests/test_explain.py`.
- Input: `orders_v1.parquet` (374,738 rows, 12 columns). Output: `orders_v1_explained.parquet` (13 columns: the 12 originals unchanged + `explanation`).
- Allowed facts only: q10, q50, q90, stock_on_hand, rule_used, order_qty, family, perishable.
- Rows: 374,738 template, 0 LLM. Max length 35 words. Run time 81.6 s in Colab (CPU).

### Templates

| rule_used | Template |
|-----------|----------|
| nonperishable_q90 | Demonstration policy: {family} is non-perishable, so the order follows the high estimate. Forecast range: low {q10}, middle {q50}, high {q90}. Stock on hand: {stock_on_hand}. Recommended order: {order_qty}. |
| perishable_q50 | Demonstration policy: {family} is perishable, so the order follows the middle estimate, a median approximation, not a calibrated median. Forecast range: low {q10}, middle {q50}, high {q90}. Stock on hand: {stock_on_hand}. Recommended order: {order_qty}. |

Numbers are display-only: whole numbers plain, others with 1 decimal.

### Acceptance rules (`validate`)

An LLM text is accepted only if all of these hold; otherwise the template is used:
1. All 6 placeholders present: {family} {q10} {q50} {q90} {stock_on_hand} {order_qty}; no unknown placeholders or stray braces.
2. No digits of its own (all numbers come from placeholders).
3. No banned claim words (unusually, critically, save, waste, accurate, high demand, their variants, SHAP, driver).
4. At most 50 words after filling.
5. DEMO wording kept ("demonstration policy"; perishable rows: "median approximation", "not a calibrated median") and no wrong-rule wording.

## Stage 2: LLM rewording on a small sample (Leen)

- Model and license: `Qwen/Qwen2.5-1.5B-Instruct`, Apache 2.0 (model page on Hugging Face).
- Runtime: Colab, Tesla T4, transformers 5.24.1, float16. First inference (one hand-written sentence): load 69.6 s including the first download, 55 tokens in 2.9 s (18.8 tokens/s), peak GPU memory 3.11 of 15.6 GB. These figures come from a separate single cell run before the notebook; the notebook's own inference cell uses a shorter sentence.
- Rows: store 11, date 2017-07-31, 20 rows (10 `nonperishable_q90`, 10 `perishable_q50`). Store and date are the lowest store number on the latest date in `orders_v1.parquet`; they were not matched to the T20 demo. Within each group the rows were sampled with `random_state=42`.
- Result: **3 rewrites accepted by `validate` (LLM), 17 rejected (template kept)**. No rewrite was identical to its template.
- Run: `notebooks/13_explain_llm_leen.ipynb` (named `10_explain_llm_leen.ipynb` at the time of the run; renamed on Dec 16 because 10 is taken on `main`; outputs cleared) on branch `nour/t21-explain` at commit 1cee58a; 106 tests passed before the run. Review sheet: `t21_rewrites_v1.csv` in restockai-work/outputs. `orders_v1_explained.parquet` was not changed and contains no LLM text.

### Prompt

System prompt (one row per call; `{tokens}`, `{keep}` and `{never}` are filled from `src/explain.py` for the row's rule):

```text
You reword a sentence. Reword only: add no facts, reasons, claims or numbers. Copy each of these tokens exactly, with its curly braces, next to the same label: {tokens}. Use these phrases word for word: {keep}. Never write: {never}. At most 40 words. Reply with the reworded text only.
```

User message: the row's template with placeholders. The model never receives the row's numbers or family name. Generation: `do_sample=True`, temperature 0.7, top_p 0.9, `torch.manual_seed(42)` once before the 20 calls, `max_new_tokens=120`.

### Validation results

| Rule | Accepted by `validate` | Template kept |
|------|------------------------|---------------|
| nonperishable_q90 | 2 | 8 |
| perishable_q50 | 1 | 9 |
| Total | 3 | 17 |

Reasons among the 17 rejected rewrites (a row can have more than one):

- Missing placeholders: 15 rows (`{family}` in 13; `{q10}`, `{q50}`, `{q90}` in 12).
- Own digits: 12 rows. In all of them the digits are the labels q10/q50/q90 written without braces, not invented values.
- Missing required phrases: 11 rows.

### Review, one line per row

`validate` results are final for rejected rows. Manual review by Nour (Dec 15) of the 3 rows that passed `validate`: 2 accepted, **1 rejected by hand** (row 372585). Final: **2 of 20 LLM rewrites used**, 18 keep the template. Decisions and reasons are in the `review` and `reason` columns of `t21_rewrites_v1.csv`.

| Row | Rule | Outcome |
|-----|------|---------|
| 372473 | nonperishable_q90 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits |
| 372585 | nonperishable_q90 | rejected by hand: adds "units" (not an allowed fact; wrong for kg families) and "Currently, there are" presents DEMO zero stock as real; template kept |
| 372550 | nonperishable_q90 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits |
| 372516 | nonperishable_q90 | LLM rewrite used: passed `validate` and manual review |
| 372501 | nonperishable_q90 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits |
| 372570 | nonperishable_q90 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits; missing "high estimate" |
| 372543 | nonperishable_q90 | template kept: missing {family}; missing "demonstration policy" |
| 372644 | nonperishable_q90 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits |
| 372588 | nonperishable_q90 | template kept: missing {family} |
| 372523 | nonperishable_q90 | template kept: missing {family}; missing "high estimate" |
| 372479 | perishable_q50 | template kept: missing "median approximation" |
| 372629 | perishable_q50 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits; missing "demonstration policy", "median approximation", "not a calibrated median" |
| 372544 | perishable_q50 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits; missing "demonstration policy", "middle estimate", "not a calibrated median" |
| 372450 | perishable_q50 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits; missing "demonstration policy" |
| 372564 | perishable_q50 | LLM rewrite used: passed `validate` and manual review |
| 372641 | perishable_q50 | template kept: missing {q10}, {q50}, {q90}; own digits; missing "median approximation", "not a calibrated median" |
| 372490 | perishable_q50 | template kept: missing {q10}, {q50}, {q90}; own digits; missing "not a calibrated median" |
| 372600 | perishable_q50 | template kept: missing "perishable", "median approximation", "not a calibrated median" |
| 372503 | perishable_q50 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits; missing "demonstration policy", "not a calibrated median" |
| 372621 | perishable_q50 | template kept: missing {family}, {q10}, {q50}, {q90}; own digits |

### Examples (template vs LLM)

Shown with placeholders, so no real data is in the repo. The templates are in the table above.

Passed `validate` (row 372516, nonperishable_q90):

> Demonstration policy: {family} is non-perishable, so orders follow the high estimate. Forecast range: low {q10}, middle {q50}, high {q90}. Current stock: {stock_on_hand}. Order recommended at {order_qty}.

Rejected, placeholders lost (row 372550, nonperishable_q90):

> Demonstration policy: Family items are non-perishable and follow a high estimate. Forecast ranges: Low q10, Middle q50, High q90. Current stock level: {stock_on_hand}. Recommended order quantity: {order_qty}.

Rejected, required phrase changed (row 372479, perishable_q50):

> Demonstration policy: {family} is perishable, hence orders follow the middle estimate, an approximate median, not a calibrated median. Forecast ranges: low {q10}, middle {q50}, high {q90}. Current stock: {stock_on_hand}. Recommended order: {order_qty}.

## T20 integration (Dec 16)

- T20 loads the table set in `RESTOCK_ORDERS_PATH`. `app/logic.py` requires the 12 T19 columns and treats `explanation` as optional; the Recommended Orders detail panel shows T20's own fixed sentence and, when the column is present, the T21 text as "Saved note". Nothing is generated at runtime.
- `tests/test_explain_t20.py` (runs once T20 is on the branch): the explained table loads in T20 with the 12 T19 columns identical (`assert_frame_equal`); a plain `orders_v1.parquet` still works; an accepted rewrite reaches T20 and an invalid one falls back to the template. With `zahraa/t20-app` merged: 280 tests pass.
- Manual check (Colab, Dec 16, during the What-If integration test): the T20 app on the real `orders_v1_explained.parquet`, store 11, 2017-07-31, showed the T21 template text as "Saved note" (e.g. item 1047679).
- The 2 manually accepted rewrites are only in `t21_rewrites_v1.csv`; `orders_v1_explained.parquet` (Stage 1, commit 217c57d) holds template text only.

## Limitations

- Stage 1 is template-based: it is not GenAI and must not be reported as GenAI.
- The policy is a demonstration policy; q50 is a median approximation, not a calibrated median; stock is DEMO zero.
- The banned-word list cannot catch every unsupported claim an LLM might phrase differently; LLM output is limited to rewording a validated template.
- No savings, waste or accuracy claims are made.
- Stage 2 is a small demonstration: 20 rows from one store and date, one model, one prompt, one seed. The 3 of 20 `validate` passes (2 of 20 after manual review) are not a general success rate.
- The small model often turned placeholders into plain words, so most rows keep the template.
- `validate` checks that placeholders are present, not that each one sits next to the right label, so manual review is still needed.