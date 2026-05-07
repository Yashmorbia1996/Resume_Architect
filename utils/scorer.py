"""
utils/scorer.py
────────────────────────────────────────────────────────────────────────────
Keyword-overlap match score between a resume (LaTeX source) and a job
description (plain text).  Returns an integer 0–100.

The score = (JD keywords found in resume) / (total JD keywords) × 100.
Stopwords and single-character tokens are excluded.
"""

from __future__ import annotations

import re

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "are", "was", "were",
    "have", "has", "had", "will", "would", "can", "could", "should", "may",
    "might", "shall", "being", "been", "from", "into", "onto", "upon",
    "about", "above", "after", "before", "between", "through", "during",
    "including", "without", "across", "within", "along", "following",
    "behind", "beyond", "plus", "except", "each", "every", "both", "few",
    "more", "most", "other", "some", "such", "than", "then", "they",
    "their", "them", "these", "those", "your", "you", "our", "we", "us",
    "its", "not", "but", "also", "all", "any", "who", "which", "how",
    "when", "where", "what", "why", "very", "just", "well", "able",
    "must", "will", "shall", "take", "make", "work", "use", "used",
    "using", "new", "get", "set", "put", "see", "one", "two", "three",
    "like", "need", "know", "help", "high", "good", "best", "key",
    "strong", "great", "fast", "wide", "large", "small", "long", "short",
}


_STEM_SUFFIXES = [
    "ization", "ations", "tion", "ments", "ment", "ities", "ity",
    "ical", "ance", "ence", "ings", "ing", "ers", "ion", "ive",
    "ize", "ed", "al", "er", "es", "s",
]


def _stem(word: str) -> str:
    for suffix in _STEM_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _strip_latex(tex: str) -> str:
    tex = re.sub(r'%.*$', '', tex, flags=re.MULTILINE)
    # Keep content inside braces — e.g. \textbf{Machine Learning} → Machine Learning
    for _ in range(5):
        tex = re.sub(r'\\[a-zA-Z]+\*?\{([^{}]*)\}', r' \1 ', tex)
    tex = re.sub(r'\\[a-zA-Z]+\*?', ' ', tex)
    tex = re.sub(r'[{}\[\]\\$]', ' ', tex)
    return tex


def _extract_keywords(text: str, is_latex: bool = False) -> set[str]:
    if is_latex:
        text = _strip_latex(text)
    text = text.lower()
    tokens = re.findall(r'[a-z0-9][a-z0-9+#&./\-]{2,}', text)
    return {_stem(t) for t in tokens if t not in _STOPWORDS}


def compute_match_score(resume_tex: str, jd_text: str) -> int:
    """Return 0–100 keyword overlap score (stem-normalized)."""
    resume_kw = _extract_keywords(resume_tex, is_latex=True)
    jd_kw     = _extract_keywords(jd_text,    is_latex=False)
    if not jd_kw:
        return 0
    matched = resume_kw & jd_kw
    return min(100, round(len(matched) / len(jd_kw) * 100))
