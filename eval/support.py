"""Shared lexical support scoring for answer evidence and source passages."""

import re

from nltk.stem.snowball import SnowballStemmer

from eval.textutil import normalize

_STEMMER = SnowballStemmer("english")
_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "with", "would",
    "you", "your", "yours", "yourself", "yourselves",
}


def key_terms(text):
    """Normalize, tokenize, remove stop words, and stem content words."""
    tokens = re.findall(r"[^\W_]+", normalize(text), flags=re.UNICODE)
    return {
        _STEMMER.stem(token)
        for token in tokens
        if token not in _STOP_WORDS
    }


def support_score(answer, source_texts):
    """Return the share of unique answer key terms found in source text."""
    source_texts = [text for text in source_texts if text and text.strip()]
    if not source_texts:
        return None
    terms = key_terms(answer)
    if not terms:
        return None
    source_terms = set()
    for text in source_texts:
        source_terms.update(key_terms(text))
    return len(terms & source_terms) / len(terms)


def support_scores(answer, evidence, source_texts):
    return {
        "evidence": support_score(answer, evidence),
        "source": support_score(answer, source_texts),
    }
