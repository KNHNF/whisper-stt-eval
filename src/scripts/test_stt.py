"""
test_stt.py

Purpose:
    Quick test script to verify Faster‑Whisper installation, model loading,
    and basic transcription functionality.

Inputs:
    - A single audio file or test sample

Outputs:
    - Printed transcription result

Usage:
    python test_stt.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


from src.stt.faster_whisper_stt import FasterWhisperSTT
from src.stt.config import SAMPLE_AUDIO

stt = FasterWhisperSTT(model_size="tiny", improved=False)
files = os.listdir(SAMPLE_AUDIO)
audio_path = os.path.join(SAMPLE_AUDIO, files[0])
result = stt.transcribe(audio_path)


print(result["text"])
