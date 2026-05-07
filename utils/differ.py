"""
utils/differ.py
─────────────────────────────────────────────────────────────────────────────
Diff-based highlight injection for LaTeX resume comparison.

Responsibilities
────────────────
• inject_highlights(baseline_body, tailored_body, changed_phrases) → str
    Wraps new/changed tokens with \\hl{} from the soul LaTeX package.

Strategy
────────
1. If the LLM returned an explicit ``changed_phrases`` list, prefer that —
   it's the most accurate signal of what changed.
2. Fallback: run a word-level diff (difflib) between baseline and tailored
   body, collecting tokens that are in the tailored version but not the
   baseline.  Group consecutive changed tokens into spans before wrapping.

IMPORTANT: LaTeX command tokens (e.g. ``\\textbf``, ``\\item``) are NEVER
highlighted — only plain text tokens are candidates.
"""

from __future__ import annotations

import re
import difflib
from typing import Sequence


# ─────────────────────────────────────────────────────────────────────────────
# Regex helpers
# ─────────────────────────────────────────────────────────────────────────────

# Matches a LaTeX command token: \word  or  \word{...}  or  \\
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?|\\\\|\\[^a-zA-Z]")

# Splits text into tokens: LaTeX commands OR plain words/punctuation runs
_TOKEN_RE = re.compile(r"(\\[a-zA-Z]+\*?(?:\{[^{}]*\})*|\\\\|\\[^a-zA-Z]|[^\s\\{}]+|[{}]|\s+)")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _is_latex_cmd(token: str) -> bool:
    return bool(_LATEX_CMD.match(token))


def _is_plain_text(token: str) -> bool:
    """Return True if the token is safe to wrap in \\hl{}."""
    t = token.strip()
    if not t:
        return False
    if _is_latex_cmd(token):
        return False
    if t in {"{", "}"}:
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def inject_highlights(
    baseline_body: str,
    tailored_body: str,
    changed_phrases: Sequence[str] | None = None,
) -> str:
    """
    Return *tailored_body* with ``\\hl{...}`` wrappers around changed content.

    Parameters
    ----------
    baseline_body : str
        Original LaTeX body (\\begin{document} … \\end{document}).
    tailored_body : str
        LLM-modified LaTeX body.
    changed_phrases : list[str] | None
        Explicit list of changed/added phrases from the LLM.
        If provided and non-empty, phrase-matching is used.
        Otherwise falls back to token-level diff.

    Returns
    -------
    str
        *tailored_body* with \\hl{} injections on changed text.
    """
    if changed_phrases:
        return _highlight_phrases(tailored_body, changed_phrases)
    return _highlight_by_diff(baseline_body, tailored_body)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1: phrase-match highlighting
# ─────────────────────────────────────────────────────────────────────────────

def _highlight_phrases(body: str, phrases: Sequence[str]) -> str:
    """
    For each phrase in *phrases*, wrap its occurrence(s) in *body* with
    ``\\hl{phrase}``.  Skips phrases already wrapped.
    """
    result = body
    for phrase in phrases:
        if not phrase.strip():
            continue
        # Skip if already highlighted
        if f"\\hl{{{phrase}}}" in result:
            continue
        # Escape for regex — phrase is literal text from resume
        escaped = re.escape(phrase)
        # Word-boundary aware: only match when not inside a \hl already
        pattern = re.compile(
            r"(?<!\\hl\{)(?<!\{)" + escaped + r"(?!\})"
        )
        replacement = r"\\hl{" + phrase.replace("\\", "\\\\") + r"}"
        new_result = pattern.sub(replacement, result)
        # Safety: verify replacement didn't break LaTeX balance
        if new_result.count("{") == new_result.count("}"):
            result = new_result
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2: token-level diff highlighting
# ─────────────────────────────────────────────────────────────────────────────

def _highlight_by_diff(baseline: str, tailored: str) -> str:
    """
    Perform a word-level diff and wrap contiguous blocks of inserted/replaced
    plain-text tokens in ``\\hl{...}``.
    """
    base_tokens   = _tokenize(baseline)
    tail_tokens   = _tokenize(tailored)

    matcher = difflib.SequenceMatcher(None, base_tokens, tail_tokens, autojunk=False)
    output: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        chunk = tail_tokens[j1:j2]
        if tag == "equal":
            output.extend(chunk)
        elif tag in ("replace", "insert"):
            output.extend(_wrap_changed_chunk(chunk))
        # "delete" → nothing to add to tailored output

    return "".join(output)


def _wrap_changed_chunk(tokens: list[str]) -> list[str]:
    """
    Wrap runs of consecutive plain-text tokens in a single ``\\hl{...}``.
    LaTeX commands inside the chunk pass through unwrapped.
    """
    result: list[str] = []
    plain_run: list[str] = []

    def flush_run():
        if plain_run:
            joined = "".join(plain_run).strip()
            if joined:
                result.append(f"\\hl{{{joined}}}")
            elif plain_run:
                result.extend(plain_run)
            plain_run.clear()

    for tok in tokens:
        if _is_plain_text(tok):
            plain_run.append(tok)
        else:
            flush_run()
            result.append(tok)
    flush_run()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Utility: remove ALL highlight wrappers (mirrors compiler.strip_highlights)
# ─────────────────────────────────────────────────────────────────────────────

def strip_highlights(tex: str) -> str:
    """Remove every ``\\hl{...}`` wrapper, keeping inner content."""
    pattern = re.compile(r"\\hl\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
    prev = None
    while prev != tex:
        prev = tex
        tex = pattern.sub(r"\1", tex)
    return tex


# ─────────────────────────────────────────────────────────────────────────────
# Utility: count highlighted regions (for the UI status badge)
# ─────────────────────────────────────────────────────────────────────────────

def count_highlights(tex: str) -> int:
    return len(re.findall(r"\\hl\{", tex))
