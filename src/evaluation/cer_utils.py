# Character Error Rate (Levenshtein)

import re

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()  # strip after substitution, see docs/METHOD_REVIEW.md finding 2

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
    ref_norm = normalize(ref)
    hyp_norm = normalize(hyp)
    if len(ref_norm) == 0:
        return 0.0
    return levenshtein(ref_norm, hyp_norm) / len(ref_norm)
