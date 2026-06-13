"""
extract_ground_truth.py

Purpose:
    Extracts LibriSpeech ground truth transcripts from .trans.txt files.
    Creates one .txt file per utterance, matching the audio filenames.
    Produces a clean folder structure for WER evaluation.

Inputs:
    - LibriSpeech .trans.txt files under dev-clean/**

Outputs:
    - ground_truth/<speaker>/<chapter>/<utt>.txt

Usage:
    python extract_ground_truth.py
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import os
import glob

from src.stt.config import LIBRISPEECH_ROOT, GROUND_TRUTH_OUTPUT

# Set output folder from config
OUTPUT_ROOT = GROUND_TRUTH_OUTPUT


def extract_ground_truth():
    # Find all .trans.txt files
    trans_files = sorted(glob.glob(
        os.path.join(LIBRISPEECH_ROOT, "**/*.trans.txt"),
        recursive=True
    ))

    print(f"Found {len(trans_files)} transcript files.")

    for trans_path in trans_files:
        folder = os.path.dirname(trans_path)

        with open(trans_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split(" ", 1)
            utt_id = parts[0]
            text = parts[1] if len(parts) > 1 else ""

            rel_folder = os.path.relpath(folder, LIBRISPEECH_ROOT)
            out_folder = os.path.join(OUTPUT_ROOT, "dev-clean", rel_folder)

            os.makedirs(out_folder, exist_ok=True)

            out_path = os.path.join(out_folder, f"{utt_id}.txt")

            with open(out_path, "w", encoding="utf-8") as out:
                out.write(text)

    print("\nGround truth extraction complete.")
    print(f"Saved to: {OUTPUT_ROOT}/")


if __name__ == "__main__":
    extract_ground_truth()
