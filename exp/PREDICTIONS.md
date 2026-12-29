# Predictions written before the data

Each entry was committed before anyone looked at the outcome. The git history shows the order.
Outcomes are in `exp/results/` and in the paper, misses included.

1. **Capacity scales with the budget** (`pred/scaling.json`, rule in `scaling.py`).
   C(b) = C(1500) b / 1500. Share of live facts in the summary = min(1, C(b)/N).
   600 characters: Sonnet 5.6 holds about 61 facts, Opus 5.6 at least 80.
   Haiku 5.5 is added when its 1500-character runs are complete.
2. **Return instead of cut** (Haiku 5.5, 1500 characters, runs named `a1500`).
   In the cut condition 57% of the lost facts were written by the model and then cut off by the harness.
   If the harness returns a text that is too long, that part of the loss should vanish.
   Prediction: the loss per compaction of old facts falls by about half, and recall at K = 32 is clearly higher.
   (The runs were started a few minutes before this line was written. No output had been read.)
3. **End-to-end jobs** (`pred/<model>.json`, method in `predict.py`): survival curves for SUM, IDX, GREP and FULL
   on seeds that were not used for calibration.

4. **Follow-up on Sonnet 5.6 and Opus 5.6** (experiments that had been run on Haiku 5.5 only). Written before the runs were started.
   - *The model shortens an over-long summary itself* (Sonnet, 1500 characters, runs named `a1500`): as for Haiku, the share of facts held
     after 32 compactions is not higher than when the harness deletes the end of the text.
     Opus is left out, because its summaries exceeded the limit in only 6% of the compactions.
   - *Compactions without new facts*: 28 further compactions cost Sonnet and Opus less than Haiku (14 percentage points), at most 5 points.
   - *Full log in the context*: accuracy falls less from 16 to 144 thousand tokens than for Haiku (32 points), at most 10 points for either model.
   - *Choice from an index of 128 files* (Opus): at least as good as Sonnet (0.79), with no gain from copying the index line first.
   - *Complete runs* (Opus, SUM and GREP): curves in `pred/claude-opus-5-6.json`, committed before those runs start.

5. **Reasoning effort** (all earlier runs used `low`). Written before the runs were started. Same seeds as the low-effort runs.
   - Haiku, summary alone, 1500 characters: with `high` effort the share of facts held after 32 compactions is at least 10 points higher
     than with `low`, and values in the summary are read correctly in at least 90% of the cases after 32 compactions. `medium` lies between.
   - Haiku: the order of the harnesses does not change. With `high` effort, IDX and GREP still answer more questions than SUM after 32 compactions.
   - Haiku, choice from an index of 128 files, reply with the file name only: at least 0.50 with `high` effort (0.06 with `low`),
     and copying the index line first then adds less than 0.10. The index is the same at both levels.
   - Sonnet, summary alone: with `high` effort the share of facts held after 16 compactions is not lower than with `low`,
     and refusals are not rarer, because the summaries are at least as dense.

6. **Effort `xhigh`** (Haiku with SUM, IDX and GREP; Sonnet with SUM). Written before any result of the `medium`, `high` or `xhigh` runs was read.
   - Compared with `high`, the share of facts held after 32 compactions (Haiku) and after 16 compactions (Sonnet) changes by less than 5 points.
     The gain from more reasoning is used up at `high`, because the length limit does not move.

## Change log

- `pred/claude-haiku-5-5.json` was recomputed while the end-to-end runs were still in progress and before any of them
  had written a result file. Reason: the Haiku probe files came from processes that had started before the presence check was fixed
  (`holds` in `harness.py`), so `in_state` was wrong for dense summaries. This enters the read rate and the lookup curves.
  Predicted survival after 8 steps, old and new: SUM 0.148 and 0.139, IDX 0.290 and 0.270, GREP 0.294 and 0.234, FULL 0.269 and 0.269.

## Outcomes

1. **Capacity scales with the budget.** Sonnet, 600 characters: predicted 61, observed 65. Opus, 600: predicted at least 80, observed 80.
   Haiku, 600: predicted 28, observed 36. Haiku, 3000: predicted 139, observed at least 184.
   Close for Sonnet and Opus, about 30% too low for Haiku at both limits.
2. **The model shortens an over-long summary instead of the harness deleting its end** (called "return instead of cut" above).
   The prediction was wrong. Haiku lost 5.9% of its older facts per compaction when it shortened the text, and 3.9% when the harness deleted the end.
   After 12 compactions the summary held 0.98 (shortened) and 0.77 (deleted) of the facts, after 32 compactions 0.35 and 0.53.
3. **Complete runs.** See `results/e2e_*.json` and the section "Predicting complete runs" of the paper.
4. **Follow-up on Sonnet and Opus.**
   - The model shortens over-long summaries itself (Sonnet): the prediction was wrong. Sonnet lost no fact in 93 compactions,
     compared with 0.8% of the older facts per compaction when the harness deleted the end of the text.
   - Compactions without new facts: right. Sonnet and Opus lost nothing.
   - Full log in the context: right. Both answered all questions correctly at 144 thousand tokens.
   - Choice from an index of 128 files (Opus): right. 1.00 with and without copying the index line.
   - Complete runs (Opus): SUM 0.93 of the steps correct (predicted 0.99), all failures were refusals. GREP 0.99 (predicted 0.98).
5. **Reasoning effort.**
   - Haiku, choice from an index of 128 files: both parts were wrong. With the file name only, 0.13 were right at `high` effort (0.06 at `low`).
     Copying the index line first raised this to 0.67 (0.66 at `low`). Haiku rarely reasons on this question, also at `high`
     (median output 8 tokens at both levels).
   - Haiku, facts held after 32 compactions: right. 0.71 at `high`, 0.63 at `medium`, 0.51 at `low`.
     Single runs differ in both directions, so five runs do not show this difference reliably.
   - Haiku, values in the summary read correctly after 32 compactions: wrong. 0.54 at `high`, predicted at least 0.90.
     The summaries hold more values, but in a notation that a later call often cannot decode.
   - Haiku, order of the harnesses: right. After 32 compactions at `high`: IDX 0.95, GREP 0.95, SUM 0.36.
   - Sonnet, facts held after 16 compactions: right. 1.00 at `high`, 0.90 at `low`. Refusals not rarer at `high`: right (2 of 3 runs at both levels).
6. **Effort `xhigh`.**
   - Sonnet after 16 compactions: right. 1.00 at `high` and `xhigh`. Haiku after 32 compactions: right. 0.69 at `xhigh`, 0.71 at `high`.
     Correct answers from the summary alone were 0.54 at `xhigh` and 0.36 at `high`, with large differences between runs.
   - Not predicted: with the file name only, Haiku was right in 0.63 of the cases at `xhigh` (0.13 at `high`), because it reasons before it answers.

## Errors found after the results were known

- `pred/claude-haiku-5-5.json`, harness FULL: one reply after 32 segments was misread by `parse_batch` (28112 followed by a source note),
  so the share of correct answers was 0.665 instead of 0.75. The committed prediction is unchanged. With the right value the predicted
  share of correct steps in steps 17 to 24 is in `results/full_corrected.json`.
