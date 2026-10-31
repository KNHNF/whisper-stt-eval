import csv
import os

import pytest

import src.evaluation.evaluate_librispeech as ev


def _make_tree(tmp_path, utts):
    """utts: list of (speaker, chapter, utt_id, ref_text)."""
    gt = tmp_path / "gt"
    tr = tmp_path / "tr"
    audio = tmp_path / "audio"
    for spk, chap, utt, text in utts:
        for root, ext in [(gt / "dev-clean", ".txt"), (tr / "tiny_baseline" / "dev-clean", ".txt")]:
            d = root / spk / chap
            d.mkdir(parents=True, exist_ok=True)
            (d / (utt + ext)).write_text(text)
        a = audio / spk / chap
        a.mkdir(parents=True, exist_ok=True)
        (a / (utt + ".flac")).write_bytes(b"")
    return gt, tr, audio


@pytest.fixture
def patched(tmp_path, monkeypatch):
    def apply(utts):
        gt, tr, audio = _make_tree(tmp_path, utts)
        monkeypatch.setattr(ev, "GROUND_TRUTH_OUTPUT", str(gt))
        monkeypatch.setattr(ev, "TRANSCRIPT_ROOT", str(tr))
        monkeypatch.setattr(ev, "LIBRISPEECH_ROOT", str(audio))
        monkeypatch.chdir(tmp_path)
    return apply


def test_collect_files_is_sorted_and_deterministic(patched):
    patched([("2", "b", "2-b-0002", "x"), ("1", "a", "1-a-0002", "x"), ("1", "a", "1-a-0001", "x")])
    names = [os.path.basename(r) for r, _, _ in ev.collect_files("tiny_baseline")]
    assert names == ["1-a-0001.txt", "1-a-0002.txt", "2-b-0002.txt"]


def test_collect_files_missing_ground_truth_is_a_clear_error(patched, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "GROUND_TRUTH_OUTPUT", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="extract_ground_truth"):
        ev.collect_files("tiny_baseline")


def test_evaluate_model_with_fake_stt_writes_csv(patched, tmp_path, monkeypatch):
    patched([("1", "a", "1-a-0001", "the cat sat on the mat")])

    class FakeSTT:
        def __init__(self, model_size, improved):
            pass

        def transcribe(self, path):
            return {"text": "The cat sit on mat."}

    monkeypatch.setattr(ev, "FasterWhisperSTT", FakeSTT)
    ev.evaluate_model("tiny_baseline")
    with open(tmp_path / "data" / "evaluation_results" / "tiny_baseline_results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert float(rows[0]["wer"]) == pytest.approx(2 / 6)


def test_evaluate_model_with_no_utterances_fails_before_loading_model(patched, tmp_path, monkeypatch):
    patched([("1", "a", "1-a-0001", "x")])
    loaded = []
    monkeypatch.setattr(ev, "FasterWhisperSTT", lambda **kw: loaded.append(kw))
    with pytest.raises(RuntimeError, match="No utterances"):
        ev.evaluate_model("tiny_baseline", max_files=0)
    assert loaded == []
