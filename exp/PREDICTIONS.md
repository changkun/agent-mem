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

## Change log

- `pred/claude-haiku-5-5.json` was recomputed while the end-to-end runs were still in progress and before any of them
  had written a result file. Reason: the Haiku probe files came from processes that had started before the presence check was fixed
  (`holds` in `harness.py`), so `in_state` was wrong for dense summaries. This enters the read rate and the lookup curves.
  Predicted survival after 8 steps, old and new: SUM 0.148 and 0.139, IDX 0.290 and 0.270, GREP 0.294 and 0.234, FULL 0.269 and 0.269.

## Outcomes

1. **Capacity scaling.** Sonnet 600: predicted 61, observed 65. Opus 600: predicted at least 80, observed 80.
   Haiku 600: predicted 28, observed 36. Haiku 3000: predicted 139, observed at least 184.
   Close for Sonnet and Opus, about 30% too low for Haiku at both limits.
2. **Return instead of cut.** Failed. Loss of old facts per compaction: 3.9% with the cut, 5.9% with the return.
   Share of facts held after 12 compactions 0.77 (cut) and 0.98 (return), after 32 compactions 0.53 and 0.35.
3. **End-to-end jobs.** See `results/e2e_*.json` and the section "Prediction of whole runs" in the paper.
