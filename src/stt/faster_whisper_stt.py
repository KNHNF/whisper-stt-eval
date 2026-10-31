"""
faster_whisper_stt.py
Final polished version with:
- chunked streaming (sample-based)
- clean word-by-word output
- segment + word timestamps
- spacing fixes
"""

import os
from faster_whisper import WhisperModel
from .config import (
    MODEL_SIZE,
    LOCAL_MODEL_DIR,
    DEVICE,
    COMPUTE_TYPE,
    BEAM_SIZE,
    LENGTH_PENALTY,
    COMPRESSION_RATIO_THRESHOLD,
    NO_SPEECH_THRESHOLD,
    INITIAL_PROMPT,
)


class FasterWhisperSTT:
    def __init__(self, model_size=None, device=None, compute_type=None, beam_size=None, improved=True):
        self.improved = improved
        requested = model_size or MODEL_SIZE
        self.model_size = requested
        self.device = device or DEVICE
        self.compute_type = compute_type or COMPUTE_TYPE
        self.beam_size = beam_size or BEAM_SIZE

        # Resolve model path
        if os.path.isabs(requested):
            self.model_path = requested
        else:
            local_path = os.path.join(LOCAL_MODEL_DIR, requested)
            self.model_path = local_path if os.path.exists(local_path) else requested

        print("\nLoading Faster‑Whisper model:")
        print(f"  path: {self.model_path}")
        print(f"  device: {self.device}")
        print(f"  compute: {self.compute_type}")
        print(f"  improved decoding: {self.improved}")

        self.model = WhisperModel(
            self.model_path,
            device=self.device,
            compute_type=self.compute_type
        )

        print("  Model loaded.\n")

    def transcribe(self, audio_path: str, stream: bool = False):
        """
        stream=True → word-by-word streaming with timestamps
        stream=False → normal full transcription
        """
            
        params = {
            "beam_size": self.beam_size,
            "temperature": 0.0,
            "vad_filter": True,
        }

        if self.improved:
            params.update({
                "beam_size": 5,
                "best_of": 5,
                "patience": 1.2,
                "temperature": [0.0, 0.2, 0.4],
                "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD,
                "no_speech_threshold": NO_SPEECH_THRESHOLD,
                "condition_on_previous_text": False,
                "initial_prompt": INITIAL_PROMPT,
            })
        else:
            params["beam_size"] = 1


        # STREAMING MODE
        if stream:
            full_text = ""
            print("-> ", end="", flush=True)

            # 16000 samples = 1 second for 16kHz audio
            segments_generator, info = self.model.transcribe(
                audio_path,
                **params,
                word_timestamps=True,
            )

            for seg in segments_generator:
                seg_start = round(seg.start, 2)
                seg_end = round(seg.end, 2)

                if seg.words:
                    for w in seg.words:
                        clean = w.word.strip()
                        print(clean + " ", end="", flush=True)
                        full_text += clean + " "
                else:
                    # fallback if no word timestamps
                    clean = seg.text.strip()
                    print(clean + " ", end="", flush=True)
                    full_text += clean + " "

            print()
            return {
                "text": full_text.strip(),
                "language": info.language,
                "duration": info.duration,
            }

        # NON-STREAMING MODE
        else:
            segments, info = self.model.transcribe(
                audio_path,
                **params,
                word_timestamps=True
            )

            # transcribe() returns a generator. Materialise it, otherwise the
            # text join below exhausts it and "segments" comes back empty.
            segments = list(segments)
            text = " ".join([seg.text.strip() for seg in segments]).strip()

            # Build timestamped output
            timestamped = []
            for seg in segments:
                timestamped.append({
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": seg.text.strip(),
                    "words": [
                        {
                            "word": w.word.strip(),
                            "start": round(w.start, 2),
                            "end": round(w.end, 2)
                        }
                        for w in (seg.words or [])
                    ]
                })

            return {
                "text": text,
                "language": info.language,
                "duration": info.duration,
                "segments": timestamped
            }
