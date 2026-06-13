"""
live_batch.py

Plays LibriSpeech audio files and does live word‑by‑word transcription
with Faster‑Whisper. Press 'q' to stop.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import glob
import time
import msvcrt

import sounddevice as sd
import soundfile as sf
import numpy as np

from src.stt.faster_whisper_stt import FasterWhisperSTT
from src.stt.config import LIBRISPEECH_ROOT


def play_audio(path):
    """
    Play audio using sounddevice with a callback-based OutputStream.
    Returns the active stream, which can be stopped instantly.
    """
    data, samplerate = sf.read(path, dtype="float32")

    # Ensure data is 2D: (frames, channels)
    if data.ndim == 1:
        data = data[:, np.newaxis]  # (frames,) -> (frames, 1)

    channels = data.shape[1]
    state = {"pos": 0, "data": data}

    def callback(outdata, frames, time_info, status):
        if status:
            # Optional: print(status)
            pass

        start = state["pos"]
        end = start + frames
        chunk = state["data"][start:end]

        if len(chunk) < frames:
            # Last chunk
            outdata[:len(chunk), :] = chunk
            outdata[len(chunk):, :] = 0
            state["pos"] = end
            raise sd.CallbackStop()
        else:
            outdata[:] = chunk
            state["pos"] = end

    stream = sd.OutputStream(
        samplerate=samplerate,
        channels=channels,
        callback=callback
    )
    stream.start()
    return stream


def live_batch_transcribe():
    stt = FasterWhisperSTT(model_size="tiny", improved=True)

    dataset_path = os.path.abspath(LIBRISPEECH_ROOT)

    audio_files = glob.glob(
        os.path.join(dataset_path, "**", "*.flac"),
        recursive=True
    )

    print(f"\nFound {len(audio_files)} audio files.")
    print("Press 'q' anytime to stop.\n")

    for audio_path in audio_files:
        print(f"\nPlaying: {audio_path}")

        stream = play_audio(audio_path)

        # Wait for audio to finish OR user presses 'q'
        while stream.active:
            if msvcrt.kbhit():
                key = msvcrt.getch().decode("utf-8", errors="ignore").lower()
                if key == "q":
                    print("\nBatch stopped by user.\n")
                    stream.stop()
                    stream.close()
                    return
            time.sleep(0.01)

        stream.stop()
        stream.close()

        print("Transcribing...\n")
        stt.transcribe(audio_path, stream=True)

        print("\n" + "-" * 60)


if __name__ == "__main__":
    live_batch_transcribe()
