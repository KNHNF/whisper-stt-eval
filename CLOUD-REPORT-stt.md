# Cloud report: STT evaluation review

## What changed
- Added bootstrap CIs (`src/evaluation/bootstrap.py`, `report_ci.py`), output in `docs/BOOTSTRAP_CI.md`.
- Added 24 tests in `tests/test_metrics.py`, all passing.
- Added `docs/METHOD_REVIEW.md` and `docs/REPRODUCIBILITY.md`, one README line linking them, and `WORKLOG.md`.
- No existing code or result CSV was changed. Reported figures are untouched.

## Main findings
1. CER is inflated by about 1.8 to 1.9 points by a trailing-space bug in `normalize()` (strip runs before punctuation removal). Re-scored CER: tiny 6.1% and 6.6%, small 3.6% and 3.5%. Draft, check: from a throwaway recomputation.
2. README WER is a mean of per-utterance WER. Corpus WER is lower (tiny baseline 11.5%, small baseline 7.6%).
3. Tiny vs small is a real gap (paired +8.8 points, CI about +2.2 to +18.1). Improved vs baseline is not distinguishable from zero for either model.
4. The 50 utterances depend on unsorted directory order. Single speaker, no tuning split.

## Could not verify
No model or audio was available, so nothing was re-transcribed and latency was not reproduced. Notebooks and Streamlit apps not run. Python version for the pinned numpy and pandas needs confirming.

## Decisions taken on Karan's behalf (shortest reversible option)
- CER bug: fixed `normalize()` in a separate commit ("Fix CER normalize trailing space"). Reported CSVs and README untouched. Rescored values are in `data/evaluation_results_rescored/cer_side_by_side.csv`:

| Run | Reported CER | Rescored CER |
|---|---|---|
| tiny baseline | 8.01% | 6.10% |
| tiny improved | 8.49% | 6.57% |
| small baseline | 5.46% | 3.64% |
| small improved | 5.39% | 3.48% |

To revert: `git revert` that one commit.

## Open items
- README still shows the old CER column; update it if the rescored values are accepted.
- Headline WER left as mean per-utterance WER; corpus WER is listed in `docs/BOOTSTRAP_CI.md`. Not changed.
- Utterance id list not committed; directory-order issue left as is.

No personal voice data was found in the repo.
