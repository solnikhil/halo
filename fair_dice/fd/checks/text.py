"""Text normalisation and hashing shared by the generator (in-split dedup) and the contamination check."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)
_HAS_DIGIT = re.compile(r"\d")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def tokens(text: str, mask_numbers: bool = True) -> list[str]:
    """Lower-cased NFKC word tokens; punctuation dropped; any token containing a digit becomes ``#``."""
    t = unicodedata.normalize("NFKC", text).lower()
    toks = _WORD.findall(t)
    if mask_numbers:
        toks = ["#" if _HAS_DIGIT.search(w) else w for w in toks]
    return toks


def normalise(text: str) -> str:
    """Normalised text: NFKC, lower case, punctuation stripped, whitespace collapsed, numbers masked as ``#``."""
    return " ".join(tokens(text, mask_numbers=True))


def exact_hash(text: str) -> str:
    return sha(text)


def norm_hash(text: str) -> str:
    return sha(normalise(text))


def shingles(text: str, n: int = 5) -> frozenset[str]:
    """Word n-grams over masked tokens. A prompt shorter than n words is one shingle (the whole token sequence)."""
    toks = tokens(text)
    if not toks:
        return frozenset()
    if len(toks) < n:
        return frozenset([" ".join(toks)])
    return frozenset(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
