import numpy as np
import pytest

from src.evaluation.wer_utils import normalize as wer_normalize, compute_wer
from src.evaluation.cer_utils import normalize as cer_normalize, levenshtein, compute_cer
from src.evaluation.bootstrap import bootstrap_ci, ratio_bootstrap_ci, paired_bootstrap_diff


def test_normalize_lowercases_and_strips_punctuation():
    assert wer_normalize("  Hello, World!  ").strip() == "hello world"


def test_normalize_leaves_trailing_space_after_final_punctuation():
    # Known quirk, documented in docs/METHOD_REVIEW.md. strip() runs before the
    # punctuation substitution, so "Hello." becomes "hello ". Kept as is so the
    # reported CER values stay reproducible.
    assert wer_normalize("Hello.") == "hello "


def test_cer_penalises_trailing_punctuation_in_hypothesis():
    # Same quirk seen through CER: one spurious edit for the trailing space.
    assert compute_cer("hello", "hello.") == pytest.approx(1 / 5)


def test_normalize_keeps_apostrophes():
    assert wer_normalize("That's FUNNY") == "that's funny"


def test_normalize_splits_hyphens():
    assert wer_normalize("well-known") == "well known"


def test_normalize_does_not_map_digits_to_words():
    # Known limitation: "1" and "one" count as a substitution.
    assert compute_wer("one", "1") == 1.0


def test_wer_and_cer_normalisers_agree():
    for s in ["A, b.", "It's-here", "x  y"]:
        assert wer_normalize(s) == cer_normalize(s)


def test_wer_identical_is_zero():
    assert compute_wer("THE CAT SAT", "the cat sat.") == 0.0


def test_wer_one_substitution():
    assert compute_wer("the cat sat", "the dog sat") == pytest.approx(1 / 3)


def test_wer_can_exceed_one():
    assert compute_wer("hi", "oh hi there you") == pytest.approx(3.0)


def test_wer_empty_hypothesis_is_one():
    assert compute_wer("the cat", "") == 1.0


def test_levenshtein_known_values():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_cer_basic():
    assert compute_cer("abcd", "abxd") == pytest.approx(0.25)


def test_cer_counts_spaces():
    assert compute_cer("a b", "ab") == pytest.approx(1 / 3)


def test_cer_empty_reference_returns_zero():
    assert compute_cer("", "anything") == 0.0


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    x = np.linspace(0, 1, 40)
    m, lo, hi = bootstrap_ci(x, n_boot=2000, seed=1)
    assert lo <= m <= hi
    assert (m, lo, hi) == bootstrap_ci(x, n_boot=2000, seed=1)


def test_bootstrap_ci_constant_input_is_degenerate():
    m, lo, hi = bootstrap_ci([0.2] * 10, n_boot=500, seed=0)
    assert m == lo == hi == pytest.approx(0.2)


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(0)
    small = rng.normal(size=20)
    large = rng.normal(size=2000)
    _, l1, h1 = bootstrap_ci(small, n_boot=2000, seed=0)
    _, l2, h2 = bootstrap_ci(large, n_boot=2000, seed=0)
    assert (h2 - l2) < (h1 - l1)


def test_bootstrap_ci_empty_raises():
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_ratio_ci_point_estimate_is_weighted():
    rate, lo, hi = ratio_bootstrap_ci([1, 0], [2, 8], n_boot=500, seed=0)
    assert rate == pytest.approx(0.1)
    assert lo <= rate <= hi


def test_ratio_ci_length_mismatch_raises():
    with pytest.raises(ValueError):
        ratio_bootstrap_ci([1, 2], [1], n_boot=10)


def test_paired_diff_detects_clear_shift():
    rng = np.random.default_rng(0)
    b = rng.uniform(0.1, 0.3, size=50)
    a = b + 0.1
    d, lo, hi, p = paired_bootstrap_diff(a, b, n_boot=2000, seed=0)
    assert d == pytest.approx(0.1)
    assert lo > 0 and p < 0.01


def test_paired_diff_identical_has_zero_difference():
    x = np.linspace(0, 1, 30)
    d, lo, hi, p = paired_bootstrap_diff(x, x, n_boot=500, seed=0)
    assert d == lo == hi == 0.0
    assert p == 1.0


def test_paired_diff_shape_mismatch_raises():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 2], [1])
