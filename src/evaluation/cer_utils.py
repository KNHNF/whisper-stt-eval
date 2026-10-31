# Character Error Rate (Levenshtein)

from src.evaluation.text_utils import normalize


def levenshtein(a: str, b: str) -> int:
    dp = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            )
    return dp[-1][-1]


def compute_cer(ref: str, hyp: str) -> float:
    """Character error rate of hyp against ref after normalisation.

    Raises ValueError if the reference is empty after normalisation. It used
    to return 0.0, which scored any hypothesis as perfect against an empty
    reference.
    """
    ref_norm = normalize(ref)
    hyp_norm = normalize(hyp)
    if len(ref_norm) == 0:
        raise ValueError(
            f"Reference has no scoreable characters after normalisation: {ref!r}"
        )
    return levenshtein(ref_norm, hyp_norm) / len(ref_norm)
