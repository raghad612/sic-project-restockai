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

- Model and license: _to be filled_
- Runtime (load time, speed, memory, GPU): _to be filled_
- Rows: demo store _, date _, about 20 rows; template vs LLM counts: _to be filled_
- Validation pass/fail counts (with the reasons from `validate`): _to be filled_
- Prompt: _to be filled_

### Examples (template vs LLM)

_2-3 examples to be filled_

## Limitations

- Stage 1 is template-based: it is not GenAI and must not be reported as GenAI.
- The policy is a demonstration policy; q50 is a median approximation, not a calibrated median; stock is DEMO zero.
- The banned-word list cannot catch every unsupported claim an LLM might phrase differently; LLM output is limited to rewording a validated template.
- No savings, waste or accuracy claims are made.
