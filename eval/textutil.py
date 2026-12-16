"""Text normalization shared by PDF-to-index evidence comparisons."""

import re
import string

_QUOTES = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
})
_PUNCTUATION = re.compile(rf"\s*([{re.escape(string.punctuation + '–—')}])\s*")


def normalize(text):
    """Canonicalize punctuation spacing and case for source/chunk comparisons."""
    text = text.translate(_QUOTES).casefold()
    text = _PUNCTUATION.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()
