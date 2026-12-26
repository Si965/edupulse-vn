from __future__ import annotations

import re
import unicodedata


_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Apply conservative normalization while preserving Vietnamese accents."""
    text = unicodedata.normalize("NFC", str(text))
    return _SPACE_RE.sub(" ", text.strip().lower())


def segment_for_phobert(text: str) -> str:
    """Normalize and word-segment Vietnamese for PhoBERT."""
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize(normalize_text(text))

