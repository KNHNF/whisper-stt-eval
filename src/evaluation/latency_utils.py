# Measure latency during STT

# src/evaluation/stt/latency_utils.py

import time

def measure_latency(stt_model, audio_path: str) -> tuple[str, float]:
    start = time.time()
    result = stt_model.transcribe(audio_path)
    end = time.time()
    latency = end - start
    return result["text"], latency
