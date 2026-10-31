import csv
import os

import pytest

from src.evaluation.cer_utils import compute_cer, levenshtein
from src.evaluation.text_utils import normalize
from src.evaluation.wer_utils import compute_wer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Hand-verified WER cases.
# ref has 6 words. "sat"->"sit" is 1 substitution, one "the" is deleted: 2/6.
def test_wer_substitution_and_deletion():
    assert compute_wer("the cat sat on the mat", "the cat sit on mat") == pytest.approx(2 / 6)


def test_wer_perfect_and_total_miss():
    assert compute_wer("the cat sat", "the cat sat") == 0.0
    assert compute_wer("the cat sat", "") == 1.0


def test_wer_can_exceed_one_with_insertions():
    # 2 reference words, 2 insertions: 2/2
    assert compute_wer("the cat", "the big black cat") == pytest.approx(1.0)
    # 1 reference word, 3 extra words: 3/1
    assert compute_wer("hi", "hi there you all") == pytest.approx(3.0)


def test_wer_ignores_case_and_punctuation():
    assert compute_wer("Hello, World!", "hello world") == 0.0


def test_wer_keeps_apostrophes_inside_words():
    assert compute_wer("that's funny", "that's funny") == 0.0
    assert compute_wer("that's funny", "thats funny") == pytest.approx(0.5)


# Hand-verified CER cases.
def test_levenshtein_classic():
    assert levenshtein("kitten", "sitting") == 3


def test_cer_kitten_sitting():
    # 3 edits over 6 reference characters
    assert compute_cer("kitten", "sitting") == pytest.approx(0.5)


def test_cer_counts_spaces_as_characters():
    # "ab cd" vs "abcd": one deleted space over 5 characters
    assert compute_cer("ab cd", "abcd") == pytest.approx(1 / 5)


def test_cer_empty_hypothesis_is_one():
    assert compute_cer("abc", "") == 1.0


def test_cer_identical_is_zero():
    assert compute_cer("Hello, World!", "hello world") == 0.0


# Empty references must fail loudly, not score as perfect.
def test_empty_reference_raises_for_both_metrics():
    for ref in ["", "   ", "!!!"]:
        with pytest.raises(ValueError):
            compute_wer(ref, "hello")
        with pytest.raises(ValueError):
            compute_cer(ref, "hello")


def test_normalize_folds_accents_instead_of_splitting_words():
    assert normalize("Café naïve") == "cafe naive"
    assert compute_wer("naïve cat", "naive cat") == 0.0


def test_normalize_collapses_whitespace_and_hyphens():
    assert normalize("  well-known   fact. ") == "well known fact"


def _rows():
    results_dir = os.path.join(REPO, "data", "evaluation_results")
    for name in sorted(os.listdir(results_dir)):
        if name.endswith("_results.csv"):
            with open(os.path.join(results_dir, name), newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    yield name, row


def test_committed_wer_reproduces_from_ref_and_hyp():
    checked = 0
    for name, row in _rows():
        assert compute_wer(row["ref"], row["hyp"]) == pytest.approx(float(row["wer"]), abs=1e-9), (name, row["utt"])
        checked += 1
    assert checked > 0


def test_committed_cer_differs_only_by_the_old_trailing_space_artefact():
    """The committed CER values were produced by a normaliser that left a
    trailing space after final punctuation, adding one spurious character
    error per such row. Recomputed CER must therefore be equal or lower, and
    never lower by more than one character. Regenerate the CSVs on a machine
    with the dataset and models to remove the difference.
    """
    checked = 0
    for name, row in _rows():
        new = compute_cer(row["ref"], row["hyp"])
        old = float(row["cer"])
        one_char = 1 / len(normalize(row["ref"]))
        assert -1e-9 <= old - new <= one_char + 1e-9, (name, row["utt"])
        checked += 1
    assert checked > 0


def test_trailing_punctuation_does_not_add_cer():
    assert compute_cer("not exactly", "Not exactly.") == 0.0
