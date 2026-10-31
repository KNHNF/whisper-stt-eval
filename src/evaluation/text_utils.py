"""Shared text normalisation for WER and CER scoring."""

import re
import unicodedata


def normalize(text: str) -> str:
    """Lowercase, fold accents, strip punctuation and collapse whitespace.

    Kept characters: a-z, 0-9 and the apostrophe. Accented letters are folded
    to their base letter first (cafe for café) so they are not split into
    separate words. Characters with no ASCII base (for example CJK) are
    dropped, so this normaliser is only meaningful for English text.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
