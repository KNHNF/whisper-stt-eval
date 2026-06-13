"""
batch_transcribe.py

Batch‑transcribe LibriSpeech audio files using Faster‑Whisper.
Supports:
    - baseline vs improved decoding
    - resume
    - clean folder structure

Output:
    transcripts/<model>_<tag>/<dataset>/<speaker>/<chapter>/<utt>.txt
"""

import os
import glob
import sys
from tqdm import tqdm

# Allow imports from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.stt.faster_whisper_stt import FasterWhisperSTT
from src.stt.config import (
    LIBRISPEECH_ROOT,
    TRANSCRIPT_ROOT,
    LIBRISPEECH_DATASET,
)


def batch_transcribe_librispeech(model_size="tiny", tag="baseline", improved=False):
    print(f"\n Batch Transcription Started ({model_size}, {tag})")

    # Load model with baseline/improved toggle
    stt = FasterWhisperSTT(model_size=model_size, improved=improved)

    # Collect all audio files
    audio_files = sorted(glob.glob(
        os.path.join(LIBRISPEECH_ROOT, "**/*.flac"),
        recursive=True
    ))

    print(f"Found {len(audio_files)} audio files.")

    # Count how many are already done
    remaining = []
    for audio_path in audio_files:
        rel = os.path.relpath(audio_path, LIBRISPEECH_ROOT)
        speaker, chapter, filename = rel.split(os.sep)
        utt_id = filename.replace(".flac", "")

        transcript_path = os.path.join(
            TRANSCRIPT_ROOT,
            f"{model_size}_{tag}",
            LIBRISPEECH_DATASET,
            speaker,
            chapter,
            utt_id + ".txt"
        )

        if not os.path.exists(transcript_path):
            remaining.append((audio_path, transcript_path))

    print(f"Remaining files to process: {len(remaining)}\n")

    # Process remaining files
    for audio_path, transcript_path in tqdm(remaining, desc="Transcribing"):
        try:
            result = stt.transcribe(audio_path)
            text = result["text"]

            os.makedirs(os.path.dirname(transcript_path), exist_ok=True)

            with open(transcript_path, "w", encoding="utf-8") as f:
                f.write(text)

        except KeyboardInterrupt:
            print("\n\nSTOPPED BY USER")
            print("Progress saved. Run again to resume.")
            return

        except Exception as e:
            print(f"\n[ERROR] Failed on {audio_path}: {e}")
            continue

    print("\nBatch Transcription Complete")
    print(f"Model: {model_size}, Tag: {tag}")
    print("All transcripts saved.\n")


if __name__ == "__main__":
    # Baseline Tiny
    # batch_transcribe_librispeech(model_size="tiny", tag="baseline", improved=False)

    # Improved Tiny
     batch_transcribe_librispeech(model_size="tiny", tag="improved", improved=True)

    # Baseline Small
    # batch_transcribe_librispeech(model_size="small", tag="baseline", improved=False)

    # Improved Small
    # batch_transcribe_librispeech(model_size="small", tag="improved", improved=True)
