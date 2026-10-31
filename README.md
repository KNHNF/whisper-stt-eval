# STT Evaluation

[![Python](https://img.shields.io/badge/Python-3.11-3572A5?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![faster-whisper](https://img.shields.io/badge/faster--whisper-1.0.3-10b981?style=flat-square)](https://github.com/SYSTRAN/faster-whisper)
[![Streamlit](https://img.shields.io/badge/Streamlit-live%20dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://whisper-stt-eval-d87gxkluyugzx8hf3rze4u.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-a78bfa?style=flat-square)](LICENSE)

Speech-to-text evaluation pipeline using Faster Whisper on LibriSpeech dev-clean. Measures WER, CER, and latency across two model sizes (tiny, small) and two decoding modes (baseline, improved).

---

## Results

50 utterances from LibriSpeech dev-clean (speaker 1272), all runs on CPU.

| Model | Decoding | Avg WER | Avg CER | Avg Latency |
|---|---|---|---|---|
| tiny | baseline | 17.3% | 8.0% | 0.53s |
| tiny | improved | 17.5% | 8.5% | 0.96s |
| small | baseline | 8.5% | 5.5% | 4.50s |
| small | improved | 8.5% | 5.4% | 5.24s |

Key takeaways:

- Small cuts WER roughly in half vs tiny (8.5% vs 17.3%) at the cost of ~9x more latency on CPU
- Improved decoding adds negligible accuracy gains but roughly doubles latency on tiny and adds ~0.7s on small
- Tiny is viable for real-time CPU use; small is better suited to batch or offline work

---

## What it does

- Transcribes `.flac` audio with `faster-whisper` (tiny or small model)
- Computes WER and CER using `jiwer` with lowercase + punctuation normalization
- Measures per-utterance wall-clock latency
- Saves results to CSV in `data/evaluation_results/`
- Streamlit dashboard showing per-model result tables, model comparisons, and transcript-level inspection

---

## Project Structure

| Path | Contents |
|---|---|
| `src/stt/` | Transcription class, config, audio utils |
| `src/evaluation/` | Main eval script, WER/CER/latency helpers |
| `src/scripts/` | Batch transcription, ground truth extraction, dataset cleaning |
| `src/streamlit_app/dashboard.py` | Cloud evaluation dashboard (deployed) |
| `src/streamlit_app/app.py` | Full local app with live transcription demo |
| `data/audio/librispeech/` | LibriSpeech dev-clean audio |
| `data/evaluation_results/` | Output CSVs (one per model/variant) |
| `notebooks/` | Per-model analysis and model comparison notebooks |

---

## Quick start (offline, no model or dataset)

The scoring code and tests need only `jiwer` and `pytest`:

```bash
pip install jiwer==3.0.3 pytest==9.2.0
python -c "from src.evaluation.wer_utils import compute_wer; from src.evaluation.cer_utils import compute_cer; r='the cat sat on the mat'; h='The cat sit on mat.'; print(compute_wer(r,h), compute_cer(r,h))"
python -m pytest
```

The example prints `0.3333333333333333 0.22727272727272727`. By hand: WER is 2 errors (one substitution, one deleted word) over 6 reference words. CER is 5 character edits (one substitution, plus the four characters of the deleted `the `) over the 22 normalised reference characters.

---

## Setup

**1. Get the dataset**

Download [LibriSpeech dev-clean](https://www.openslr.org/12) and extract to `data/audio/librispeech/dev-clean/`.

**2. Get the models**

Faster Whisper models download automatically on first run. To use a local copy, set the path in `src/stt/config.py`:

```python
LOCAL_MODEL_DIR = "path/to/faster-whisper/models"
```

**3. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # macOS/Linux
```

**4. Install dependencies**

```bash
pip install -r requirements-dev.txt
```

---

## Running the Evaluation

The full run needs the dataset, a Faster Whisper model and several steps in order:

```bash
python src/scripts/extract_ground_truth.py   # reference .txt files
python src/scripts/batch_transcribe.py       # transcripts; edit the model/tag at the bottom of the file
python -m src.evaluation.evaluate_librispeech
```

`evaluate_librispeech` only scores utterances that have a ground truth file, a transcript file from `batch_transcribe.py` and the `.flac` audio. It then re-transcribes the audio itself for timing and scoring, so the batch transcripts act as an availability filter. If nothing matches it stops with an error naming what is missing.

Or use the PowerShell script:

```powershell
.\run_evaluation.ps1
```

`evaluate_all()` in `evaluate_librispeech.py` currently evaluates only `small_improved`, on the first 50 utterances in sorted order. To run other variants, edit its `models` list:

```python
models = ["tiny_baseline", "tiny_improved", "small_baseline", "small_improved"]
```

Results are saved to `data/evaluation_results/{model}_results.csv` with columns: `utt`, `wer`, `cer`, `latency`, `ref`, `hyp`.

---

## Decoding Modes

**Baseline** - minimal decoding, fast:
```python
beam_size=1, temperature=0.0, vad_filter=True
```

**Improved** - fuller search with fallback (also uses `vad_filter=True`):
```python
beam_size=5, best_of=5, patience=1.2,
temperature=[0.0, 0.2, 0.4],
compression_ratio_threshold=2.4,
no_speech_threshold=0.6,
condition_on_previous_text=False,
initial_prompt="Transcribe the audio clearly."
```

---

## Streamlit

**Cloud dashboard** (evaluation results, no model required):

[whisper-stt-eval.streamlit.app](https://whisper-stt-eval-d87gxkluyugzx8hf3rze4u.streamlit.app/)

**Local app** (includes live transcription demo):

```bash
streamlit run src/streamlit_app/app.py
```

The local app requires `requirements-dev.txt` and a Faster Whisper model (tiny or small). The cloud dashboard only needs `requirements.txt` and runs from the pre-computed CSVs.

---

## Tech Stack

| Tool | Use |
|---|---|
| faster-whisper | Transcription (CTranslate2 backend) |
| jiwer | WER / CER computation |
| LibriSpeech dev-clean | Evaluation dataset |
| Pandas | Data handling |
| Streamlit | Dashboard |
| Jupyter | Exploratory notebooks |

---

## Limitations

- All latency figures are on CPU (int8 compute); GPU would reduce them significantly
- Evaluation covers 50 utterances from a single speaker (1272), not representative of broader acoustic diversity
- Improved decoding does not meaningfully reduce WER on this dataset; the overhead may not be worth it for CPU deployments
- No punctuation or casing in WER calculation (both ref and hyp are lowercased and stripped of punctuation before scoring)
- Normalisation is for English text: accents are folded to the base letter and characters with no ASCII base are dropped
- An empty reference raises `ValueError` in both `compute_wer` and `compute_cer` instead of returning a score
- The committed CSVs were produced before a CER normalisation fix (a trailing space after final punctuation added one spurious character error per row). Recomputing CER from the stored `ref` and `hyp` columns gives equal or slightly lower values on most rows; WER is unaffected. The CER column in the table above has not been regenerated
- The tests use a fake model, so they do not check transcription quality or real `faster-whisper` behaviour

---

## Future Work

- Evaluate on a broader speaker and noise variety
- Add GPU latency benchmarks for comparison
- Experiment with language model rescoring
- Test medium and large-v2 models
- Add confidence / word-level timestamp export

---

## Author

**Karan Homayounfar** · MSc Data Science, UWE Bristol
[Portfolio](https://karan-portfolio-al7.pages.dev) · [LinkedIn](https://linkedin.com/in/karan-homayounfar) · [GitHub](https://github.com/KNHNF)

## License

MIT
