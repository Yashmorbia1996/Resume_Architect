"""
utils/scorer.py
────────────────────────────────────────────────────────────────────────────
Keyword match score between a resume (LaTeX) and a job description (plain text).

How it works:
  1. Extract only the Responsibilities + Qualifications sections from the JD.
     Everything else (company intro, benefits, legal) is ignored.
  2. If no structured sections are found, fall back to the full JD text.
  3. Extract skill keywords from both resume and the JD requirements text
     (min 4 chars, stemmed, stopwords removed).
  4. Score = matched keywords / total JD requirement keywords × 100.
"""

from __future__ import annotations

import re

# ── Stopwords ─────────────────────────────────────────────────────────────────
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
    "provide", "ensure", "support", "require", "include", "related",
    "based", "level", "role", "team", "company", "position", "job",
    "candidate", "applicant", "hire", "hiring", "apply", "application",
    "equal", "opportunity", "employer", "discriminate", "disability",
    "veteran", "protected", "status", "legally", "accommodations",
    "benefit", "benefits", "insurance", "medical", "dental", "vision",
    "reimbursement", "parental", "leave", "salary", "compensation",
    "annual", "annually", "stock", "units", "rsu", "401k",
    "exceptional", "talent", "revolutionary", "innovative", "dynamic",
    "environment", "results", "deliver", "customers", "please",
    "demonstrate", "possess", "thrive", "enjoy",
}

# ── Section header patterns for Responsibilities and Qualifications ───────────
# Each tuple: (compiled regex to detect section start, weight)
# Sections are extracted in order; content runs until the next known header.
_SECTION_HEADERS = re.compile(
    r'^\s*('
    r'key\s+job\s+responsibilities?'
    r'|responsibilities?'
    r"|what\s+you'?ll?\s+do"
    r'|your\s+responsibilities?'
    r'|role\s+responsibilities?'
    r'|duties'
    r'|basic\s+qualifications?'
    r'|minimum\s+qualifications?'
    r'|required\s+qualifications?'
    r'|requirements?'
    r'|preferred\s+qualifications?'
    r'|nice\s+to\s+have'
    r'|bonus\s+qualifications?'
    r"|what\s+we'?re?\s+looking\s+for"
    r'|what\s+you\s+bring'
    r'|qualifications?'
    r')\s*[:\-–]?\s*$',
    re.I | re.MULTILINE,
)

# Headers that signal we've left the requirements zone (stop collecting)
_STOP_HEADERS = re.compile(
    r'^\s*('
    r'about\s+(us|the\s+(company|team|role))'
    r'|who\s+we\s+are'
    r'|company\s+overview'
    r'|benefits?'
    r'|compensation'
    r'|salary'
    r'|perks?'
    r'|equal\s+opportunity'
    r'|our\s+culture'
    r'|why\s+(join|us|work)'
    r')\s*[:\-–]?\s*$',
    re.I | re.MULTILINE,
)


def extract_requirements_text(jd: str) -> str:
    """
    Return only the Responsibilities + Qualifications text from a JD.
    Falls back to the full JD (minus obvious boilerplate) if no sections found.
    """
    lines = jd.splitlines()
    collected: list[str] = []
    inside = False

    for line in lines:
        stripped = line.strip()

        # Check if this line is a "stop" header (benefits, legal, etc.)
        if _STOP_HEADERS.match(stripped):
            inside = False
            continue

        # Check if this line is a requirements section header
        if _SECTION_HEADERS.match(stripped):
            inside = True
            continue  # skip the header line itself, collect the content below

        if inside:
            collected.append(line)

    result = "\n".join(collected).strip()

    # Fallback: no structured sections found — strip obvious boilerplate instead
    if not result:
        result = _strip_boilerplate_fallback(jd)

    return result


_REQUIREMENT_SIGNALS = re.compile(
    r'\b('
    r'experience\s+(with|in|leading|managing|building|designing|developing|using)'
    r'|knowledge\s+of'
    r'|proficien'
    r'|degree\s+in'
    r'|bachelor|master|phd'
    r'|understanding\s+of'
    r'|ability\s+to'
    r'|demonstrated'
    r'|hands.on'
    r'|proven'
    r'|famili'
    r')\b',
    re.I,
)

_RESPONSIBILITY_SIGNALS = re.compile(
    r'^\s*('
    r'(you\s+will\s+|will\s+)?(lead|own|drive|design|develop|build|manage|execute'
    r'|deliver|collaborate|partner|define|write|create|maintain|support|work\s+with'
    r'|ensure|review|oversee|conduct|perform|analyse|analyze|establish|implement)'
    r')',
    re.I | re.MULTILINE,
)

_BOILERPLATE_SIGNALS = re.compile(
    r'\b(equal\s+opportunity|salary|compensation|benefits|insurance|401k'
    r'|stock\s+unit|rsu|parental|disability|veteran|accommodat'
    r'|annually|per\s+year|sign.on|restricted\s+stock'
    r'|our\s+culture|who\s+we\s+are|about\s+(us|amazon|the\s+company)'
    r'|job\s+id|company\s*[-–])\b',
    re.I,
)


def _strip_boilerplate_fallback(jd: str) -> str:
    """
    Used when the JD has no detectable section headers.
    Keeps lines that look like requirements or responsibilities;
    drops lines that look like legal/benefits boilerplate.
    """
    kept: list[str] = []
    for line in jd.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue
        if _BOILERPLATE_SIGNALS.search(stripped):
            continue  # skip boilerplate
        # Keep if it looks like a requirement or a responsibility bullet
        if (
            _REQUIREMENT_SIGNALS.search(stripped)
            or _RESPONSIBILITY_SIGNALS.match(stripped)
            or stripped.startswith(('•', '-', '–', '*', '◦'))
        ):
            kept.append(line)
        # Also keep short technical noun phrases (skills list lines)
        elif len(stripped) < 120 and not re.search(r'\b(we are|we re|our team|amazon)\b', stripped, re.I):
            kept.append(line)
    return "\n".join(kept).strip()


# ── Stemmer ───────────────────────────────────────────────────────────────────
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


# ── LaTeX stripper ────────────────────────────────────────────────────────────
def _strip_latex(tex: str) -> str:
    tex = re.sub(r'%.*$', '', tex, flags=re.MULTILINE)
    for _ in range(5):
        tex = re.sub(r'\\[a-zA-Z]+\*?\{([^{}]*)\}', r' \1 ', tex)
    tex = re.sub(r'\\[a-zA-Z]+\*?', ' ', tex)
    tex = re.sub(r'[{}\[\]\\$]', ' ', tex)
    return tex


# ── Keyword extractor ─────────────────────────────────────────────────────────
def _extract_keywords(text: str, is_latex: bool = False) -> set[str]:
    if is_latex:
        text = _strip_latex(text)
    text = text.lower()
    raw = re.findall(r'[a-z][a-z0-9+#&./\-]{3,}', text)
    tokens = [t.rstrip('./,-') for t in raw]
    return {_stem(t) for t in tokens if t not in _STOPWORDS and len(t) >= 4}


# ── Public API ────────────────────────────────────────────────────────────────
def compute_match_score(resume_tex: str, jd_text: str) -> int:
    """
    Score based only on Responsibilities + Qualifications sections of the JD.
    Returns 0–100.
    """
    requirements_text = extract_requirements_text(jd_text)
    resume_kw = _extract_keywords(resume_tex, is_latex=True)
    jd_kw     = _extract_keywords(requirements_text, is_latex=False)
    if not jd_kw:
        return 0
    matched = resume_kw & jd_kw
    return min(100, round(len(matched) / len(jd_kw) * 100))
