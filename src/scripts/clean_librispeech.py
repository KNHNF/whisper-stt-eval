"""
clean_librispeech.py

Purpose:
    Cleans and normalises LibriSpeech transcripts.
    Removes punctuation, normalises whitespace, and prepares text
    for WER evaluation or dataset analysis.

Inputs:
    - Raw LibriSpeech .trans.txt files

Outputs:
    - Cleaned text files or processed dataset

Usage:
    python clean_librispeech.py
"""

import os
import csv
import glob

from .config import LIBRISPEECH_ROOT, DATASET_CSV




def extract_transcript(trans_file, audio_id):
    """
    Given a .trans.txt file and an audio ID (e.g. 1272-128104-0000),
    return the matching transcript line.
    """
    with open(trans_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(audio_id):
                # Remove the ID and keep only the text
                return line[len(audio_id):].strip()
    return None


def clean_librispeech():
    os.makedirs("src/dataset", exist_ok=True)

    # 3. Find all .flac files
    audio_files = glob.glob(
        os.path.join(LIBRISPEECH_ROOT, "**/*.flac"),
        recursive=True
    )

    rows = []

    for audio_path in audio_files:
        # Example audio_path:
        # data/.../1272-128104-0000.flac

        filename = os.path.basename(audio_path)
        audio_id = filename.replace(".flac", "")

        # 4. Find the matching .trans.txt file
        folder = os.path.dirname(audio_path)
        trans_file = os.path.join(folder, audio_id.split("-")[0] + "-" + audio_id.split("-")[1] + ".trans.txt")

        if not os.path.exists(trans_file):
            print(f" Transcript file missing for: {audio_path}")
            continue

        # 5. Extract ground truth text
        transcript = extract_transcript(trans_file, audio_id)

        if transcript is None:
            print(f" No transcript found for: {audio_id}")
            continue

        rows.append([audio_path, transcript])

    # 6. Write dataset.csv
    with open(DATASET_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_path", "transcript"])
        writer.writerows(rows)

    print(f"\n Dataset created: {DATASET_CSV}")
    print(f"Total pairs: {len(rows)}")


if __name__ == "__main__":
    clean_librispeech()
