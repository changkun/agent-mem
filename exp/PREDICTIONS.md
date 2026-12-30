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

7. **Longer runs** (Haiku 5.5, `low`, 72 steps, files `e2e_*_long.jsonl`). Question: does the failure rate stop rising?
   Written before the runs were started. Steps 1 to 24 are the runs that are already known (same seeds, same prompts), so only steps 25 to 72 are new.
   Seeds 500 to 515 for IDX and GREP, 500 to 509 for SUM and SUMX. If money is left after all three experiments, seeds 516 to 519 are added for IDX and GREP.
   This depends on the cost only, and no result is read before that.
   - Theory (`pred/long_claude-haiku-5-5.json`, nothing refitted), share of wrong steps in steps 1-24, 25-48 and 49-72:
     SUM 0.56, 0.88, 0.92. IDX 0.28, 0.35, 0.35. GREP 0.29, 0.31, 0.28. With lookups fixed at their value for 24 files: IDX 0.28, 0.37, 0.39 and GREP 0.29, 0.35, 0.36.
   - Rule for the decision: the change from steps 25-48 to steps 49-72, mean of IDX and GREP per seed, bootstrap over seeds.
     The rate *levels off* if the upper end of the 95% interval is below +0.10. It *keeps rising* if the lower end is above 0.
     Both can hold (a slow rise). If neither holds, the runs do not decide the question.
     For comparison: a linear continuation of the rise in steps 1 to 24 would add about +0.36 for IDX.
   - SUM is not used for this rule. Its rate is close to 1, so it cannot rise much.
8. **Equal amount of context** (Haiku 5.5, `low`). Question: is a store better than a longer summary that uses the same context?
   - Single questions, seeds 0 to 9, K = 32. The index of IDX has about 6300 characters, so SUM and GREP get a limit of 7800 = 1500 + 6300 characters. GREP is also run at 3000.
     SUM1 is SUM with one question per call, on the questions of the harnesses with a store. It tests whether the question format matters.
     Predictions: SUM at 7800 characters answers at least 0.90 correctly. IDX (known: 0.89) is not better than SUM at 7800 by more than 0.05.
     GREP at 7800 is better than SUM at 7800 by less than 0.05. SUM1 differs from SUM by less than 0.05 on the same questions.
     The fitted retention model says that a summary of 7800 characters holds 0.64 of the facts. It was already too low at 3000 characters, so we expect it to be wrong here.
   - Complete runs: SUMX is SUM with a limit of 1500 + 200 t characters at step t, the size of summary plus index in IDX.
     Theory: 0.46, 0.80, 0.90 wrong steps, much worse than IDX. Our own expectation without a model: SUMX is not worse than IDX by more than 0.10 in steps 49-72.
9. **A full summary without new facts** (Haiku 5.5, `low`, 1500 characters, seeds 0 to 9, files `idle*_fill*.jsonl`). Question: does compaction alone cause forgetting?
   The existing chains are continued after 8, 16 and 32 segments with 28 segments that contain no fact. After 32 segments the summary cannot hold all facts.
   Measure: share of the facts held at the start that are still held after 28 compactions. Known before: 0.86 after 4 segments with facts (6 runs).
   - The capacity theory without carry loss says 1.00 for every start. The fitted model has a carry rate of 0.966 per compaction, which gives 0.38.
   - Our own expectation: between the two, and lower for a start after 32 segments than after 4.
   - Rule: compaction alone causes forgetting in a full summary if the upper end of the 95% interval for the start after 32 segments is below 0.95.
     New facts cause more forgetting than compaction alone if, from the same summaries after 16 segments, more facts survive 16 compactions without new facts
     than 16 compactions with new facts (95% interval of the paired difference above 0; facts that were changed later are left out).
10. **Does the failure rate with a store level off? A repetition of prediction 7 with new runs** (Haiku 5.5, `low`, files `e2e_*_repeat.jsonl`, analysis `repeat.py`).
   Prediction 7 ended undecided: the change was +0.035 (-0.029 to 0.105) with 16 runs. This item, the theory's prediction and the analysis script
   were committed before the first call of the new runs.
   - Runs: 37 for IDX and 37 for GREP, seeds 520 to 556, 68 steps. No earlier run used these seeds. Prompts, limits and tools are unchanged.
     37 runs give a power of about 80% for *levels off* if the true change is the +0.035 of the first test. If the true change is larger, the test can end undecided again.
   - Rule, as before: the change from steps 25-48 to steps 49-68, mean of IDX and GREP per seed. The rate *levels off* if the upper end of the 95% interval
     is below +0.10. It *keeps rising* if the lower end is above 0. Both can hold (a slow rise). Otherwise the runs do not decide the question.
     New condition: the result has to hold with the bootstrap interval of prediction 7 and with a t interval.
   - The rule uses the new runs only. The combination with the 16 earlier runs is reported, but it does not decide, because we planned this test after we had seen them.
   - *Levels off* means here that any remaining rise is smaller than 0.10 over about 22 steps. It does not prove that the rate is constant.
     We therefore also report the upper end of the interval as the largest rise that the data allow.
   - Theory (`pred/long_claude-haiku-5-5_520-556.json`, nothing refitted), wrong steps in steps 1-24, 25-48 and 49-68: IDX 0.27, 0.34, 0.34. GREP 0.28, 0.30, 0.27.
     With constant lookup success: IDX 0.27, 0.36, 0.37 and GREP 0.28, 0.34, 0.35. The change is -0.02, or +0.01 with constant lookup success.
   - Our own expectation: a change between 0 and +0.07, and *levels off* by the rule. We expect about 0.17, 0.35 and 0.38 wrong steps, as in the first test.
   - Further results that we will report: each harness alone, the share of needed facts in the summary, the success if the fact is in the summary and if it is not.
   - Spending limit 25 USD, expected 22.3 USD. The runs start in the order of the seeds. If the limit stops runs, we use the seeds that both harnesses completed.

## Change log

- `pred/claude-haiku-5-5.json` was recomputed while the end-to-end runs were still in progress and before any of them
  had written a result file. Reason: the Haiku probe files came from processes that had started before the presence check was fixed
  (`holds` in `harness.py`), so `in_state` was wrong for dense summaries. This enters the read rate and the lookup curves.
  Predicted survival after 8 steps, old and new: SUM 0.148 and 0.139, IDX 0.290 and 0.270, GREP 0.294 and 0.234, FULL 0.269 and 0.269.

- Prediction 7, last window: steps 49-68 instead of 49-72, for all harnesses. Reason: the experiments cost more than estimated, and the runs of IDX and GREP
  stopped at the spending limit between steps 61 and 72. Step 68 is the last step that all 32 runs can reach within the limit. It was chosen from the cost
  and the number of finished steps only, before any result of IDX or GREP was read. Seeds 516 to 519 are not run.
  The predictions for steps 49-68 come from the same stored curves (`step` in `pred/long_claude-haiku-5-5.json`). The rule is unchanged.

## Outcomes

1. **Capacity scales with the budget.** Sonnet, 600 characters: predicted 61, observed 65. Opus, 600: predicted at least 80, observed 80.
   Haiku, 600: predicted 28, observed 36. Haiku, 3000: predicted 139, observed at least 184.
   Close for Sonnet and Opus, about 25% too low for Haiku at both limits.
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
7. **Longer runs** (`results/long.json`, steps 49 to 68 instead of 49 to 72, see the change log).
   - Decision rule: **undecided**. The share of wrong steps with a store rose by 0.04 (-0.029 to 0.105) from steps 25-48 to steps 49-68.
     The upper end is just above the threshold of 0.10. From steps 1-24 to steps 25-48 it had risen by 0.18 (0.13 to 0.22).
   - Wrong steps in the last period, predicted and observed: SUM 0.92 and 0.91, IDX 0.35 and 0.39, GREP 0.28 and 0.38.
     With constant lookup success: IDX 0.38, GREP 0.36, which is closer.
8. **Equal amount of context.**
   - SUM at 7800 characters answers at least 0.90: wrong. 0.74 on all questions, 0.71 on the questions of the harnesses with a store.
     The summaries held 0.74 of the facts. The fitted model had said 0.64, which was closer than our own expectation.
   - IDX is not better by more than 0.05: the difference was 0.17 (0.00 to 0.36). Without one run whose summary contained setup text of the client
     it is 0.11 (-0.03 to 0.26). So the prediction was wrong on average, but the difference is not reliable.
   - GREP at 7800 is better by less than 0.05: wrong. The difference was 0.24 (0.09 to 0.40).
   - SUM1 differs from SUM by less than 0.05: not confirmed. -0.10 at 1500, -0.07 at 3000 and -0.01 at 7800 characters, no difference is reliable.
   - Complete runs: the theory was wrong for SUMX (0.89 wrong steps in the last period predicted, 0.24 observed). Our own expectation was right:
     SUMX made 0.14 fewer wrong steps than IDX (0.02 to 0.25).
9. **A full summary without new facts.**
   - Compaction alone causes forgetting: yes by the rule. After a start with 32 segments, 0.59 (0.32 to 0.85) of the facts were left.
   - The capacity theory without carry loss (1.00) was wrong. The fitted model (0.38) lies inside the interval, but the losses are sudden
     and not constant as the model assumes. Our own expectation (between the two, lower than after 4 segments) was right.
   - New facts cause more forgetting than compaction alone: not shown from the same summaries after 16 segments (difference 0.06, -0.23 to 0.30).

10. **Repetition of prediction 7 with new runs** (`results/repeat.json`, 37 runs per harness, all complete, no run stopped).
   - Decision rule: **both parts hold**. The share of wrong steps rose by 0.049 from steps 25-48 to steps 49-68
     (bootstrap interval 0.012 to 0.087, t interval 0.009 to 0.089). The upper end is below 0.10 (*levels off*) and the lower end is above 0 (*keeps rising*).
     The result is a slow rise and not a constant rate. From steps 1-24 to steps 25-48 the share had risen by 0.117 (0.088 to 0.145).
   - Theory: wrong. The predicted change of -0.02 lies outside the interval. The prediction with constant lookup success (+0.01) is just inside.
     The theory expected that the share of needed facts in the summary stays nearly constant (0.57 to 0.55). It fell from 0.50 to 0.40 (IDX) and from 0.48 to 0.43 (GREP).
   - Our own expectation of the change (0 to +0.07) was right. We had expected 0.17, 0.35 and 0.38 wrong steps and observed 0.18, 0.29 and 0.34.
   - Each harness alone: IDX +0.056 (0.005 to 0.106), GREP +0.043 (-0.009 to 0.095).
   - Success if the fact is in the summary, steps 25-48 and 49-68: IDX 0.84 and 0.80, GREP 0.80 and 0.80. If it is not: IDX 0.59 and 0.57, GREP 0.70 and 0.65. No change is reliable.
   - All 53 runs together: +0.045 (0.010 to 0.079).
   - Post hoc checks (`results/repeat_checks.json`, planned after the result was read): per 24 steps the rise was 0.12 at first and 0.05 later
     (difference -0.063, -0.124 to -0.002). The new runs made fewer errors than the first runs in steps 25-48 (0.29 against 0.35, p = 0.02), and as many in steps 1-24.
     SUMX made 0.11 fewer wrong steps in the last period than the new IDX runs (-0.02 to 0.24, different logs), so its advantage in prediction 8 is not confirmed.

Costs of predictions 7 to 9: 14.83 USD at list price, estimated before the runs: about 10 USD. Prediction 10: 21.80 USD, estimated 22.3 USD.

## Errors found after the results were known

- `pred/claude-haiku-5-5.json`, harness FULL: one reply after 32 segments was misread by `parse_batch` (28112 followed by a source note),
  so the share of correct answers was 0.665 instead of 0.75. The committed prediction is unchanged. With the right value the predicted
  share of correct steps in steps 17 to 24 is in `results/full_corrected.json`.
