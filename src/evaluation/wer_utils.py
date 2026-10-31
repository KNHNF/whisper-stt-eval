# Word Error Rate with normalization

from jiwer import wer

from src.evaluation.text_utils import normalize


def compute_wer(ref: str, hyp: str) -> float:
    """Word error rate of hyp against ref after normalisation.

    Raises ValueError if the reference has no words after normalisation,
    because WER is undefined (division by zero reference words).
    """
    ref_norm = normalize(ref)
    hyp_norm = normalize(hyp)
    if not ref_norm:
        raise ValueError(
            f"Reference has no scoreable words after normalisation: {ref!r}"
        )
    return wer(ref_norm, hyp_norm)
