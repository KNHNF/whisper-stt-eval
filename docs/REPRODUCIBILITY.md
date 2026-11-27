# Reproducibility guide

## Environment

The README badges give Python 3.11. Pinned versions are in `requirements-dev.txt` (faster-whisper 1.0.3, jiwer 3.0.3). Draft, check: `numpy==2.4.2` and `pandas==3.0.1` need a recent Python (3.11 may be too old for them); confirm the original interpreter version.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Data

1. Download LibriSpeech dev-clean from https://www.openslr.org/12 and extract to `data/audio/librispeech/dev-clean/`. The audio is not committed.
2. Set paths in `src/stt/config.py` (copy from `config_template.py`).
3. Reference transcripts are produced by `src/scripts/extract_ground_truth.py`.

Known gap: the evaluation takes the first 50 files in directory order (see `docs/METHOD_REVIEW.md`, finding 4). To reproduce the published subset, use speaker 1272 and the 50 utterance ids listed in the `utt` column of any file in `data/evaluation_results/`.

## Running the evaluation

```bash
python -m src.evaluation.evaluate_librispeech
```

By default `evaluate_all()` runs `small_improved` only. Edit the `models` list to run all four. Each run overwrites its CSV in `data/evaluation_results/`, so work on a copy if you want to keep the committed results.

Latency depends on the CPU, thread count and background load. Expect different absolute timings on other hardware. WER and CER should match closely, but beam search and temperature fallback can vary slightly across library versions.

## Recomputing confidence intervals

No model or audio is needed. This reads the committed CSVs only:

```bash
python -m src.evaluation.report_ci
```

It writes `docs/BOOTSTRAP_CI.md` with a fixed seed (20261127) and 10000 resamples, so output is deterministic for fixed numpy and jiwer versions.

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests cover normalisation, WER, CER, Levenshtein distance and the bootstrap functions. They need numpy and jiwer only.

## Checklist for a fresh run

1. Record Python, faster-whisper, jiwer and numpy versions.
2. Record CPU model, core count and compute type (int8 on CPU).
3. Save the exact list of utterance ids used.
4. Discard the first transcription as warm-up before timing (not done in the current code).
5. Compare against the committed CSVs with `report_ci` rather than by eye.
