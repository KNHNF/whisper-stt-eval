# Word Error Rate with normalization

import re
from jiwer import wer

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()  # strip after substitution, see docs/METHOD_REVIEW.md finding 2

def compute_wer(ref: str, hyp: str) -> float:
    ref_norm = normalize(ref)
    hyp_norm = normalize(hyp)
    return wer(ref_norm, hyp_norm)
