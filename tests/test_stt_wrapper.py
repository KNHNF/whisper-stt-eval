import types

import pytest

import src.stt.faster_whisper_stt as mod
from src.evaluation.latency_utils import measure_latency


def _seg(start, end, text, words):
    return types.SimpleNamespace(
        start=start,
        end=end,
        text=text,
        words=[types.SimpleNamespace(word=w, start=start, end=end) for w in words],
    )


class FakeModel:
    """Mimics WhisperModel.transcribe: returns a one-shot generator."""

    last_kwargs = None

    def __init__(self, *args, **kwargs):
        pass

    def transcribe(self, audio_path, **kwargs):
        FakeModel.last_kwargs = kwargs
        segs = [
            _seg(0.0, 1.0, " hello there", [" hello", " there"]),
            _seg(1.0, 2.0, " general", [" general"]),
        ]
        info = types.SimpleNamespace(language="en", duration=2.0)
        return (s for s in segs), info


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(mod, "WhisperModel", FakeModel)


def test_non_streaming_returns_text_and_segments(fake):
    out = mod.FasterWhisperSTT(model_size="tiny", improved=False).transcribe("x.flac")
    assert out["text"] == "hello there general"
    # Regression: the segment list used to be empty because the generator
    # was consumed by the text join.
    assert len(out["segments"]) == 2
    assert [w["word"] for w in out["segments"][0]["words"]] == ["hello", "there"]


def test_streaming_with_improved_decoding_does_not_raise(fake):
    # Regression: condition_on_previous_text was passed twice (via params
    # and explicitly), which is a TypeError in improved mode.
    out = mod.FasterWhisperSTT(model_size="tiny", improved=True).transcribe("x.flac", stream=True)
    assert out["text"] == "hello there general"


def test_baseline_and_improved_use_documented_settings(fake):
    mod.FasterWhisperSTT(model_size="tiny", improved=False).transcribe("x.flac")
    base = FakeModel.last_kwargs
    assert base["beam_size"] == 1 and base["temperature"] == 0.0 and base["vad_filter"] is True

    mod.FasterWhisperSTT(model_size="tiny", improved=True).transcribe("x.flac")
    imp = FakeModel.last_kwargs
    assert imp["beam_size"] == 5 and imp["best_of"] == 5 and imp["patience"] == 1.2
    assert imp["temperature"] == [0.0, 0.2, 0.4]
    assert imp["condition_on_previous_text"] is False


def test_measure_latency_returns_text_and_nonnegative_seconds():
    class Stt:
        def transcribe(self, path):
            return {"text": "abc"}

    text, secs = measure_latency(Stt(), "x.flac")
    assert text == "abc" and secs >= 0.0
