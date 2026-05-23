"""
preprocessing.py
================
Lean text cleaner used at train and predict time.

Mirrors the original `wordopt()` logic from the source notebook so that
the saved TF-IDF vectorizer remains 1:1 compatible: lowercase, strip
URLs, HTML, bracketed text, punctuation, digits and stray newlines.

No NLTK / spaCy runtime dependency. Vectorizer + classifiers do the
heavy lifting; over-aggressive lemmatization tended to hurt accuracy
on this dataset.
"""

from __future__ import annotations

import re
import string
from typing import Iterable, List

_RE_BRACKETS  = re.compile(r"\[.*?\]")
_RE_URL       = re.compile(r"https?://\S+|www\.\S+")
_RE_HTML      = re.compile(r"<.*?>+")
_RE_NEWLINE   = re.compile(r"\n")
_RE_WORDDIGIT = re.compile(r"\w*\d\w*")
_RE_NONWORD   = re.compile(r"\W")
_RE_WS        = re.compile(r"\s+")
_PUNCT_TABLE  = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    """Clean a single news string for TF-IDF input."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    text = text.lower()
    text = _RE_BRACKETS.sub("", text)
    text = _RE_NONWORD.sub(" ", text)
    text = _RE_URL.sub("", text)
    text = _RE_HTML.sub("", text)
    text = text.translate(_PUNCT_TABLE)
    text = _RE_NEWLINE.sub(" ", text)
    text = _RE_WORDDIGIT.sub("", text)
    text = _RE_WS.sub(" ", text).strip()
    return text


def clean_batch(texts: Iterable[str]) -> List[str]:
    return [clean_text(t) for t in texts]


# Backward-compatible alias (matches the notebook's name)
wordopt = clean_text
