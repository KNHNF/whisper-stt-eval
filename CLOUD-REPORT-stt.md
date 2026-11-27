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

## Needs Karan's decision
- Fix `normalize()` and rescore CER from the saved CSVs, then update the README?
- Switch the headline to corpus WER, or label the current figure as mean per-utterance WER?
- Commit the list of 50 utterance ids?

No personal voice data was found in the repo.
