# Measure latency during STT

import time


def measure_latency(stt_model, audio_path: str) -> tuple[str, float]:
    """Return (transcript text, wall-clock seconds) for one transcription."""
    start = time.perf_counter()
    result = stt_model.transcribe(audio_path)
    end = time.perf_counter()
    return result["text"], end - start
