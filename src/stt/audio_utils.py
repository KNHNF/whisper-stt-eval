"""
audio_utils.py

Purpose:
    Utility functions for handling audio preprocessing tasks such as
    loading audio, resampling, normalising, trimming silence, and
    preparing audio for Faster‑Whisper transcription.

Inputs:
    - Raw audio files (.wav, .flac, .mp3)

Outputs:
    - Preprocessed audio arrays or temporary files

Usage:
    Imported by FasterWhisperSTT and other STT modules.
"""

import soundfile as sf

def load_audio(path: str):
    audio, sr = sf.read(path)
    return audio, sr