# RESULT

Branch: `cloud/whisper-stt-eval-2026-11-02`. Repo: `KNHNF/whisper-stt-eval` (attached, no substitution). Date of run: 2026-10-31 (sandbox clock).

## What changed

Bugs fixed, each with a test that fails on the original code (confirmed by stashing the fixes and re-running: 9 of the 24 tests fail on the original source, the rest pass because they cover behaviour that was already correct).

1. `FasterWhisperSTT.transcribe` (non-streaming): `segments` is a generator. The text join consumed it, so the returned `segments` list was always empty. Now materialised with `list()` first.
2. `FasterWhisperSTT.transcribe(stream=True)` with `improved=True`: `condition_on_previous_text` was passed twice (inside `**params` and explicitly), which is a `TypeError` at call time. Removed the duplicate. I also removed `chunk_length=16000`: the comment says samples, but faster-whisper's `chunk_length` is in seconds, so the value was wrong. This removal is a judgement call, see "Unverified".
3. CER normalisation: the old `normalize` left a trailing (or leading) space after final punctuation, which added one phantom character error to most rows. `normalize` now strips after collapsing whitespace.
4. `compute_cer` returned 0.0 for an empty reference, scoring any hypothesis as perfect. It now raises `ValueError` with a clear message. `compute_wer` already raised, but with an unclear jiwer message ("one or more references are empty strings"); it now raises the same clear `ValueError`.
5. `normalize` was duplicated in `wer_utils.py` and `cer_utils.py`. Moved to `src/evaluation/text_utils.py`. It also now folds accents (`naïve` was being split into `na ve`, giving a spurious extra word error). LibriSpeech is ASCII, so this does not affect the committed data.
6. `evaluate_librispeech.py`: `os.listdir` order made "first 50 utterances" non-deterministic across machines; now sorted. A missing ground truth folder now raises an error naming the script to run. Zero matching utterances now raises a clear `RuntimeError` before the slow model load (previously the model loaded, then `ZeroDivisionError` or `IndexError`). `max_files=0` previously meant "all"; it now means zero and errors. Filename stripping uses a suffix slice instead of `str.replace`.
7. `latency_utils.py`: `time.time()` replaced with `time.perf_counter()` (monotonic, higher resolution).
8. `run_evaluation.ps1` called a module path that does not exist (`src.evaluation.stt.evaluate_librispeech`). Corrected to `src.evaluation.evaluate_librispeech`. Not run, because there is no PowerShell or Windows venv here.
9. Added `pytest.ini` (`testpaths = tests`) because pytest otherwise collects `src/scripts/test_stt.py`, which is a script that loads a model and fails at import.
10. README: added an offline quick start with a hand-checked example, the real order of steps for a full run, what `evaluate_all()` actually runs, the `vad_filter` detail for improved decoding, and extra limitations. No results were changed.

New dependency: `pytest==9.2.0` in `requirements-dev.txt` only, needed to run the tests. Nothing added to `requirements.txt`.

Line endings: the Python sources and the `.ps1` file are CRLF in the repo. I preserved CRLF in every file I edited so the diff is small.

## What I read

Read in full: `README.md`, `requirements.txt`, `requirements-dev.txt`, `run_evaluation.ps1`, `.gitignore`, `src/evaluation/*.py`, `src/stt/*.py`, `src/scripts/test_stt.py`, `src/scripts/extract_ground_truth.py`, `src/scripts/batch_transcribe.py`, `src/streamlit_app/dashboard.py`, and the header and first rows of the result CSVs.

Not read (or only listed): `src/streamlit_app/app.py`, `src/scripts/live_batch.py`, `src/scripts/clean_librispeech.py`, the three notebooks, `src/streamlit_app/README.md`, `notebooks/README.md`. Bugs may exist there.

There were no tests in the repo before this branch.

## WER and CER hand checks

All encoded as tests in `tests/test_metrics.py`.

* WER: `the cat sat on the mat` vs `the cat sit on mat`: 1 substitution + 1 deletion over 6 words = 2/6.
* WER with insertions: `the cat` vs `the big black cat` = 2/2; `hi` vs `hi there you all` = 3/1 (WER above 1 is expected, not a bug).
* WER: empty hypothesis = 1.0; case and punctuation ignored; apostrophes kept (`that's` vs `thats` is a word error).
* CER: `kitten` vs `sitting` = 3 edits over 6 characters (classic Levenshtein example); `ab cd` vs `abcd` = 1/5 (spaces count as characters); `abc` vs empty = 1.0.
* The README example (`the cat sat on the mat` vs `The cat sit on mat.`) was checked by hand (WER 2/6, CER 5/22) and then run; the code agrees.

Consistency check against the committed data: for every row of all four result CSVs, WER recomputed from the stored `ref` and `hyp` equals the stored `wer` to 1e-9. The stored `cer` does not: it differs from the fixed code on most rows, always by at most one character, always in the direction explained by fix 3. This is pinned by `test_committed_cer_differs_only_by_the_old_trailing_space_artefact`. I did not rewrite the CSVs or the README CER column, because I cannot regenerate them here and recomputing from stored text alone would not be a fresh run. I also did not put any recomputed metric values in this file.

## Tests, real output

Command: `python3 -m pytest -v` (Python 3.13, jiwer 3.0.3, pytest 9.2.0, no `faster_whisper` installed; `tests/conftest.py` registers a stand-in module and the tests use a fake model).

```
============================= test session starts ==============================
platform linux -- Python 3.13.18, pytest-9.2.0, pluggy-1.7.0 -- /usr/local/bin/python3
cachedir: .pytest_cache
rootdir: /home/user/whisper-stt-eval
configfile: pytest.ini
testpaths: tests
plugins: anyio-4.15.1
collecting ... collected 24 items

tests/test_evaluate_librispeech.py::test_collect_files_is_sorted_and_deterministic PASSED [  4%]
tests/test_evaluate_librispeech.py::test_collect_files_missing_ground_truth_is_a_clear_error PASSED [  8%]
tests/test_evaluate_librispeech.py::test_evaluate_model_with_fake_stt_writes_csv PASSED [ 12%]
tests/test_evaluate_librispeech.py::test_evaluate_model_with_no_utterances_fails_before_loading_model PASSED [ 16%]
tests/test_metrics.py::test_wer_substitution_and_deletion PASSED         [ 20%]
tests/test_metrics.py::test_wer_perfect_and_total_miss PASSED            [ 25%]
tests/test_metrics.py::test_wer_can_exceed_one_with_insertions PASSED    [ 29%]
tests/test_metrics.py::test_wer_ignores_case_and_punctuation PASSED      [ 33%]
tests/test_metrics.py::test_wer_keeps_apostrophes_inside_words PASSED    [ 37%]
tests/test_metrics.py::test_levenshtein_classic PASSED                   [ 41%]
tests/test_metrics.py::test_cer_kitten_sitting PASSED                    [ 45%]
tests/test_metrics.py::test_cer_counts_spaces_as_characters PASSED       [ 50%]
tests/test_metrics.py::test_cer_empty_hypothesis_is_one PASSED           [ 54%]
tests/test_metrics.py::test_cer_identical_is_zero PASSED                 [ 58%]
tests/test_metrics.py::test_empty_reference_raises_for_both_metrics PASSED [ 62%]
tests/test_metrics.py::test_normalize_folds_accents_instead_of_splitting_words PASSED [ 66%]
tests/test_metrics.py::test_normalize_collapses_whitespace_and_hyphens PASSED [ 70%]
tests/test_metrics.py::test_committed_wer_reproduces_from_ref_and_hyp PASSED [ 75%]
tests/test_metrics.py::test_committed_cer_differs_only_by_the_old_trailing_space_artefact PASSED [ 79%]
tests/test_metrics.py::test_trailing_punctuation_does_not_add_cer PASSED [ 83%]
tests/test_stt_wrapper.py::test_non_streaming_returns_text_and_segments PASSED [ 87%]
tests/test_stt_wrapper.py::test_streaming_with_improved_decoding_does_not_raise PASSED [ 91%]
tests/test_stt_wrapper.py::test_baseline_and_improved_use_documented_settings PASSED [ 95%]
tests/test_stt_wrapper.py::test_measure_latency_returns_text_and_nonnegative_seconds PASSED [100%]

============================== 24 passed in 0.63s ==============================
```

## What I could not check

* Anything that needs a real model, audio, or LibriSpeech: no model weights or dataset in the sandbox, and the tests use a fake model. The wrapper tests prove call shapes and generator handling, not that real `faster-whisper` 1.0.3 accepts every kwarg.
* `faster-whisper` itself was not installed, so I did not confirm the `chunk_length` unit from its source.
* The PowerShell script, the Streamlit dashboard, `app.py` and the notebooks were not run.
* The live Streamlit URL and the badges in the README were not opened (sandbox blocks most hosts).
* Whether `requirements-dev.txt` installs cleanly on a fresh machine (for example `keyboard` and `sounddevice` on Linux). Not attempted.

## Unverified claims

* README results table: its averages agree with the CSV means at the stated precision, but I did not re-run any model, so the underlying runs are unverified. The CER column is known to be slightly overstated (fix 3).
* README statements about latency ratios, "viable for real-time CPU use", and that improved decoding gives negligible gain are the author's interpretation of one 50 utterance, single speaker run. Not tested here.
* Fix 2, `chunk_length` removal: based on my reading that the parameter is in seconds. If the author intended a different behaviour, restore it deliberately with a sensible value.
* The Python 3.11 badge and the pinned versions (for example `numpy==2.4.2`, `pandas==3.0.1`) were not checked against each other.

## Needs the laptop

1. Install the real dependencies and run `python -m pytest` there to confirm the same result with real `faster_whisper` importable.
2. Re-run the four variants (extract ground truth, batch transcribe, evaluate) to regenerate the CSVs with the fixed CER, then update the README table from the new CSVs. Do this before any new results are quoted.
3. Confirm `chunk_length` handling and `stream=True` against the real library.
4. Run `run_evaluation.ps1` on Windows with the venv.
5. Open the Streamlit link and check the cloud dashboard still loads after the data refresh.

## Missing before this could be called portfolio ready

* Regenerated results (CER fix) and a README table that is traceable to a committed run command and commit.
* An exact dataset licence and citation note (check the terms on the OpenSLR page; I did not verify them), and a statement of the exact 50 utterances used (the first 50 in sorted order of speaker 1272, now deterministic).
* Evidence beyond one speaker: more speakers, and noisy audio. Currently the headline comparison rests on 50 clean utterances from one speaker, with no confidence intervals or significance statement.
* CI (a GitHub Actions run of `pytest`) and a pinned minimal test requirements file.
* `src/stt/config.py` is tracked and contains a personal `E:/` path, while `config_template.py` says not to upload it. Pick one pattern (environment variables or a template with `config.py` ignored).
* `evaluate_all()` is hardcoded to one variant and 50 files; add command line arguments (model, variant, limit, output path).
* Unused config: `BEAM_SIZE` is only used in baseline and `LENGTH_PENALTY` is never used; improved decoding hardcodes its own values.
* `batch_transcribe.py` prints and continues on a per-file error, so failures only show up later as missing utterances. Collect and report a failure count at the end. It also imports `tqdm`, which is not listed (it is pulled in transitively by `huggingface_hub`, not guaranteed).
* The dashboard hardcodes the takeaway text and reads CSVs by a cwd-relative path, so it only works when launched from the repo root.
* `src/` has no `__init__.py` (works as a namespace package today); add one or package properly.
* Review the files I did not read: `app.py`, `live_batch.py`, `clean_librispeech.py`, notebooks.
* Error analysis: a short, evidence based section on the worst utterances would be more convincing than aggregate numbers alone. I looked at only two rows, so I make no claim about the error pattern.
