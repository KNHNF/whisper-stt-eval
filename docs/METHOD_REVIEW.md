# Evaluation method review

Review of the evaluation as it stands on this branch. No reported figure was changed. Items marked Draft, check are assumptions to confirm.

## What was checked

All four result CSVs were reloaded. Mean WER, mean CER and mean latency match the README table to the stated precision. WER recomputed from the `ref` and `hyp` columns matches the stored WER to about 1e-16 (see the consistency check in `docs/BOOTSTRAP_CI.md`).

## Findings

### 1. README WER is a mean of per-utterance WER, not corpus WER

`evaluate_librispeech.py` averages per-utterance WER. Utterances range from 2 to 68 reference words (mean 16.5), so a two-word utterance with one error (WER 0.5) weighs the same as a 68-word utterance. Corpus WER (total errors over total reference words) is lower on every run: tiny baseline 11.5% against 17.3%, small baseline 7.6% against 8.5%. Both are valid, but the README should say which it reports. Corpus WER is the usual convention and is what other published LibriSpeech figures use.

### 2. Trailing-space bug inflates CER

In `normalize()`, `strip()` runs before the punctuation substitution. A hypothesis ending in a full stop becomes `"hello "`. The reference has no punctuation, so CER charges one edit per such utterance. Recomputing CER with a final strip, on the saved ref and hyp columns:

| Run | Reported CER | CER with final strip |
|---|---|---|
| tiny baseline | 8.0% | 6.1% |
| tiny improved | 8.5% | 6.6% |
| small baseline | 5.5% | 3.6% |
| small improved | 5.4% | 3.5% |

The size of the effect (about 1.8 to 1.9 points) is large relative to the CER differences quoted in the README. WER is not affected, because jiwer splits on whitespace. Resolution (decision taken for Karan, easy to revert): `normalize()` in `wer_utils.py` and `cer_utils.py` now strips after the substitution, in its own commit labelled as the CER fix. The saved CSVs and the README table are NOT changed. Rescored CER is written side by side to `data/evaluation_results_rescored/cer_side_by_side.csv` by `python -m src.evaluation.rescore_cer`. WER is unaffected. Open: whether to update the README CER column and regenerate the CSVs.

### 3. Normalisation gaps

- Digits are kept but never mapped to words. LibriSpeech references spell numbers out, so a hypothesis of "1" against "one" counts as an error. Only 1 to 2 hypotheses per run contain a digit, so the effect on these 50 utterances is small.
- Hyphens become spaces on both sides, which is consistent.
- `normalize()` is duplicated in `wer_utils.py` and `cer_utils.py`. A test checks they agree, but a single shared function would remove the risk.
- Whisper's own text normaliser is not used, so figures are not directly comparable with Whisper paper tables.

### 4. Dataset and splits

- 50 utterances, one speaker (1272), dev-clean only. The README already states this. Confidence intervals are wide as a result, and they only reflect utterance sampling, not speaker or recording variation.
- The 50 utterances come from `os.listdir` order in `collect_files`, which is filesystem dependent and not sorted. A different machine could pick a different 50. Fix: sort the listing, or commit the list of utterance ids (ids only, no audio).
- There is no separate tuning set. If the "improved" decoding parameters were chosen by looking at these 50 utterances, the comparison is optimistic. Draft, check: the repo does not say how they were chosen.
- LibriSpeech is read audiobook speech. Results do not transfer to conversational or noisy audio.

### 5. Confidence intervals

The repo had none. Bootstrap CIs are now in `docs/BOOTSTRAP_CI.md`. Main readings, all at 95%:

- Tiny against small is a real difference: paired WER gap about 8.8 points, interval roughly +2.2 to +18.1.
- Improved against baseline is not distinguishable from zero for either model (tiny +0.17 points, small -0.03 points, intervals straddle zero). The README says "negligible accuracy gains", which the data supports; it is stronger to say no detectable difference.
- Latency intervals are narrow for tiny and baseline small, wider for small improved (4.69 to 6.07 s), which suggests a few slow utterances.

### 6. Latency method

- `latency_utils.py` uses `time.time()`. `time.perf_counter()` is the better clock for short intervals.
- No warm-up run is excluded, so first-call model load or cache effects can leak into the mean. Draft, check: not visible in the CSVs because rows are sorted by WER, not by run order.
- `collect_files` requires a transcript file to exist for each utterance, but `evaluate_model` then ignores it and transcribes again. The path check is only a filter.
- `evaluate_all()` currently lists only `small_improved`. Running it as committed regenerates one CSV, not four.

### 7. Personal data

The repo contains no audio (`.gitignore` excludes `data/**` except result CSVs and all common audio extensions). The CSVs hold LibriSpeech public-domain book text and model output. No personal voice data was found, so nothing needed to be left alone.

## Not verified

- No model was run. Transcription, latency and the `faster-whisper` pipeline could not be re-executed here (no audio, no model weights, no CPU timing comparable to the original machine).
- Notebooks and Streamlit apps were not run or reviewed in depth.
