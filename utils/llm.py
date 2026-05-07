"""
utils/llm.py
─────────────────────────────────────────────────────────────────────────────
LLM-powered resume tailoring layer.

Responsibilities
────────────────
• split_preamble_body(tex)    → (preamble_str, body_str)
• tailor_resume(baseline_tex, jd_text, api_key) → TailorResult
• suggest_shorter_bullets(tailored_tex, api_key) → list[BulletSuggestion]

The LLM is ONLY ever given the document body (everything after \begin{document}).
The preamble is *never* sent to or modified by the model.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import Optional

try:
    import openai
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False

try:
    import anthropic as _anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False


def _is_claude(model: str) -> bool:
    return model.startswith("claude")


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TailorResult:
    """
    Returned by ``tailor_resume``.

    Attributes
    ----------
    preamble : str
        Untouched LaTeX preamble (everything up to and including \\begin{document}).
    tailored_body : str
        Modified document body (\\begin{document} … \\end{document}).
    full_tex : str
        Convenience: preamble + tailored_body.
    changed_phrases : list[str]
        Phrases/words the LLM added or rewrote (used by differ.py to inject \\hl{}).
    model_used : str
        Which OpenAI model was called.
    raw_response : str
        Full LLM response text for debugging.
    """
    preamble: str = ""
    tailored_body: str = ""
    full_tex: str = ""
    changed_phrases: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    note: str = ""
    model_used: str = ""
    raw_response: str = ""
    error: str = ""


@dataclass
class BulletSuggestion:
    """A shorter alternative for one bullet point that overflows the page."""
    original: str
    suggestion: str
    reason: str


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX splitting helpers
# ─────────────────────────────────────────────────────────────────────────────

_BEGIN_DOC = r"\begin{document}"
_END_DOC   = r"\end{document}"

def split_preamble_body(tex: str) -> tuple[str, str]:
    """
    Split a full LaTeX document into ``(preamble, body)``.

    * *preamble*: everything up to and INCLUDING ``\\begin{document}``
    * *body*:     everything from ``\\begin{document}`` to ``\\end{document}``
                  (both tags included so the body is a standalone valid fragment).
    """
    begin_idx = tex.find(_BEGIN_DOC)
    if begin_idx == -1:
        raise ValueError("No \\begin{document} found in LaTeX source.")
    end_idx = tex.find(_END_DOC)
    if end_idx == -1:
        raise ValueError("No \\end{document} found in LaTeX source.")

    preamble = tex[: begin_idx + len(_BEGIN_DOC)]
    body     = tex[begin_idx: end_idx + len(_END_DOC)]
    return preamble, body


def rejoin(preamble: str, body: str) -> str:
    """Combine preamble and body back into a full LaTeX document."""
    # avoid double \begin{document}
    if body.startswith(_BEGIN_DOC):
        return preamble + "\n" + body
    return preamble + "\n" + _BEGIN_DOC + "\n" + body + "\n" + _END_DOC


# ─────────────────────────────────────────────────────────────────────────────
# Core tailoring call
# ─────────────────────────────────────────────────────────────────────────────

_TAILOR_SYSTEM = textwrap.dedent("""\
    You are an expert resume writer and LaTeX specialist.
    Your job is NOT to maximise a keyword score. Your job is to make the
    resume more accurately describe the candidate's real experience using
    language the hiring manager will recognise.

    ── THE ONLY ALLOWED CHANGE ──────────────────────────────────────────────
    You may reword a phrase only when BOTH conditions are true:
      (a) The candidate demonstrably has that experience in the baseline, AND
      (b) The JD describes the same underlying skill with different words.

    Example of a VALID change:
      Baseline: "designed production fixtures to control critical tolerances"
      JD wants:  "custom tooling and hardware design for electro-mechanical systems"
      → Reword is fair because the candidate actually did this.

    Example of an INVALID change:
      Baseline: no mention of robotics, AI, or motion control
      JD wants:  "robotics systems design"
      → Do NOT add it. Skip it and list it as a gap instead.

    ── WHAT YOU MUST NEVER DO ───────────────────────────────────────────────
    • Introduce any tool, technology, domain, methodology, or certification
      that does not appear in the baseline. Period.
    • Make a bullet longer than the original — same character count or shorter.
    • Add new bullets, new skill entries, or new sections.
    • Change numbers, dates, company names, or claimed achievements.
    • Make changes purely to add JD keywords — every change must reflect
      something real in the baseline.

    ── STRUCTURAL RULES (output will break if violated) ─────────────────────
    1. Return ONLY the modified LaTeX body starting with \\begin{document}.
       No prose, no fences, nothing before the LaTeX.
    2. Never touch \\usepackage, \\documentclass, margins, or layout commands.
    3. If no genuine improvements exist, return the body unchanged.

    ── OUTPUT BLOCKS (append after the LaTeX body) ──────────────────────────

    %%CHANGES%%
    ["verbatim new phrase 1", "verbatim new phrase 2", ...]
    %%END%%

    %%GAPS%%
    ["JD requirement not in candidate's background", ...]
    %%ENDGAPS%%

    %%NOTE%%
    2-3 plain-English sentences: what was reworded and why, what was skipped
    and why. Be honest if very few changes were possible.
    %%ENDNOTE%%
""")

_TAILOR_USER = textwrap.dedent("""\
    === RESUME BODY ===
    {body}

    === JOB REQUIREMENTS (responsibilities + qualifications only) ===
    {jd}
""")


def tailor_resume(
    baseline_tex: str,
    jd_text: str,
    api_key: str,
    model: str = "claude-opus-4-7",
) -> TailorResult:
    """
    Ask the LLM to tailor the resume body to the job description.
    Supports both Anthropic (claude-*) and OpenAI (gpt-*) models.
    Only the body is sent — the preamble stays on the client side.
    """
    try:
        preamble, body = split_preamble_body(baseline_tex)
    except ValueError as exc:
        return TailorResult(error=str(exc))

    from utils.scorer import extract_requirements_text
    requirements = extract_requirements_text(jd_text)
    if not requirements.strip():
        requirements = jd_text  # fallback if no sections detected

    prompt = _TAILOR_USER.format(body=body, jd=requirements)

    if _is_claude(model):
        if not _ANTHROPIC_AVAILABLE:
            return TailorResult(error="anthropic package not installed. Run: pip install anthropic")
        try:
            client = _anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                system=_TAILOR_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
        except Exception as exc:
            return TailorResult(error=f"Anthropic API error: {exc}")
    else:
        if not _OPENAI_AVAILABLE:
            return TailorResult(error="openai package not installed. Run: pip install openai")
        try:
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _TAILOR_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.3,
                max_tokens=4096,
            )
            raw = response.choices[0].message.content or ""
        except Exception as exc:
            return TailorResult(error=f"OpenAI API error: {exc}")

    import json as _json

    # ── Parse %%CHANGES%% ────────────────────────────────────────────────────
    changed_phrases: list[str] = []
    changes_match = re.search(r"%%CHANGES%%\s*(\[.*?\])\s*%%END%%", raw, re.DOTALL)
    if changes_match:
        try:
            changed_phrases = _json.loads(changes_match.group(1))
        except Exception:
            changed_phrases = []
        tailored_body = raw[: changes_match.start()].strip()
        remainder = raw[changes_match.end():]
    else:
        tailored_body = raw.strip()
        remainder = ""

    # ── Parse %%GAPS%% ───────────────────────────────────────────────────────
    gaps: list[str] = []
    gaps_match = re.search(r"%%GAPS%%\s*(\[.*?\])\s*%%ENDGAPS%%", remainder, re.DOTALL)
    if gaps_match:
        try:
            gaps = _json.loads(gaps_match.group(1))
        except Exception:
            gaps = []

    # ── Parse %%NOTE%% ───────────────────────────────────────────────────────
    note = ""
    note_match = re.search(r"%%NOTE%%\s*(.*?)\s*%%ENDNOTE%%", remainder, re.DOTALL)
    if note_match:
        note = note_match.group(1).strip()

    # Safety: ensure document tags present
    if _BEGIN_DOC not in tailored_body:
        tailored_body = _BEGIN_DOC + "\n" + tailored_body
    if _END_DOC not in tailored_body:
        tailored_body = tailored_body + "\n" + _END_DOC

    full_tex = preamble + "\n" + tailored_body

    return TailorResult(
        preamble=preamble,
        tailored_body=tailored_body,
        full_tex=full_tex,
        changed_phrases=changed_phrases,
        gaps=gaps,
        note=note,
        model_used=model,
        raw_response=raw,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Concise-alternative suggestions (used when page > 1)
# ─────────────────────────────────────────────────────────────────────────────

_SHORTEN_SYSTEM = textwrap.dedent("""\
    You are an expert resume editor. The resume below has overflowed to a
    second page. Return ONLY a JSON array of objects, each with keys:
      "original"   : the full original bullet text (verbatim LaTeX)
      "suggestion" : a shorter rewrite that preserves all key achievements
      "reason"     : one-sentence explanation of what was trimmed

    Rules:
    • Target the 3-5 longest bullets first.
    • Never remove quantified achievements (numbers, %).
    • Keep LaTeX commands intact.
    • Return valid JSON and nothing else.
""")


def suggest_shorter_bullets(
    tailored_tex: str,
    api_key: str,
    model: str = "claude-opus-4-7",
) -> list[BulletSuggestion]:
    """
    Ask the LLM for concise alternatives to the longest bullets when
    the compiled PDF overflows to a second page.
    """
    try:
        _, body = split_preamble_body(tailored_tex)
    except ValueError:
        body = tailored_tex

    if _is_claude(model):
        if not _ANTHROPIC_AVAILABLE:
            return []
        try:
            client = _anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model=model,
                max_tokens=2048,
                system=_SHORTEN_SYSTEM,
                messages=[{"role": "user", "content": body}],
            )
            raw = response.content[0].text
        except Exception:
            return []
    else:
        if not _OPENAI_AVAILABLE:
            return []
        try:
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SHORTEN_SYSTEM},
                    {"role": "user",   "content": body},
                ],
                temperature=0.2,
                max_tokens=2048,
            )
            raw = response.choices[0].message.content or "[]"
        except Exception:
            return []

    import json as _json
    try:
        items = _json.loads(raw)
    except Exception:
        # Try to extract JSON array from messy response
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                items = _json.loads(match.group())
            except Exception:
                return []
        else:
            return []

    suggestions = []
    for item in items:
        if isinstance(item, dict):
            suggestions.append(
                BulletSuggestion(
                    original=item.get("original", ""),
                    suggestion=item.get("suggestion", ""),
                    reason=item.get("reason", ""),
                )
            )
    return suggestions


# ─────────────────────────────────────────────────────────────────────────────
# Apply a single bullet suggestion (used by Streamlit approve button)
# ─────────────────────────────────────────────────────────────────────────────

def apply_bullet_suggestion(
    tex_source: str, original: str, replacement: str
) -> str:
    """
    Replace *original* bullet text with *replacement* in *tex_source*.
    Uses a plain string replace (safe because bullet text is unique).
    """
    if original in tex_source:
        return tex_source.replace(original, replacement, 1)
    # Fallback: try stripped comparison
    for line in tex_source.splitlines():
        if original.strip() in line.strip():
            return tex_source.replace(line, line.replace(original.strip(), replacement.strip()), 1)
    return tex_source  # unchanged if not found


# ─────────────────────────────────────────────────────────────────────────────
# Chat-based refinement
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RefineResult:
    updated_tex: str = ""
    changed_phrases: list[str] = field(default_factory=list)
    assistant_message: str = ""
    error: str = ""


_REFINE_SYSTEM = textwrap.dedent("""\
    You are an expert resume editor. The user is reviewing a tailored resume and
    will give you specific instructions to improve it. Your job is to apply their
    exact instructions to the current tailored version.

    STRICT RULES:
    1. Return the updated LaTeX body first, starting with \\begin{document}.
       No prose before the LaTeX.
    2. NEVER change \\usepackage, \\documentclass, margins, or structure.
    3. NEVER invent achievements or numbers not in the original baseline.
    4. Apply ONLY what the user asks for — do not make unrequested changes.
    5. After the LaTeX body, append this block (no code fences):
       %%CHANGES%%
       ["changed phrase 1", "changed phrase 2", ...]
       %%END%%
    6. After %%END%%, write a short plain-English summary (2–4 sentences) of
       exactly what you changed and why, prefixed with %%SUMMARY%%:
       %%SUMMARY%%
       <your explanation here>
""")

_REFINE_USER = textwrap.dedent("""\
    === ORIGINAL BASELINE BODY ===
    {baseline_body}

    === JOB REQUIREMENTS (responsibilities + qualifications only) ===
    {jd}

    === CURRENT RESUME (what you are editing) ===
    {current_body}

    === USER INSTRUCTION ===
    {instruction}
""")


def refine_resume_chat(
    baseline_tex: str,
    current_tailored_tex: str,
    jd_text: str,
    chat_history: list[dict],
    user_message: str,
    api_key: str,
    model: str = "claude-opus-4-7",
) -> RefineResult:
    """
    Apply a user chat instruction to the current tailored resume.
    chat_history is a list of {"role": "user"|"assistant", "content": str}.
    Returns RefineResult with updated_tex, changed_phrases, and assistant_message.
    """
    try:
        _, baseline_body = split_preamble_body(baseline_tex)
        preamble, current_body = split_preamble_body(current_tailored_tex)
    except ValueError as exc:
        return RefineResult(error=str(exc))

    from utils.scorer import extract_requirements_text
    requirements = extract_requirements_text(jd_text) or jd_text

    # Build the user turn with full context on the first message,
    # then just the instruction for follow-ups
    first_turn = not chat_history
    if first_turn:
        user_content = _REFINE_USER.format(
            baseline_body=baseline_body,
            jd=requirements,
            current_body=current_body,
            instruction=user_message,
        )
    else:
        user_content = (
            f"=== UPDATED CURRENT RESUME ===\n{current_body}\n\n"
            f"=== USER INSTRUCTION ===\n{user_message}"
        )

    messages = chat_history + [{"role": "user", "content": user_content}]

    if _is_claude(model):
        if not _ANTHROPIC_AVAILABLE:
            return RefineResult(error="anthropic package not installed.")
        try:
            client = _anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                system=_REFINE_SYSTEM,
                messages=messages,
            )
            raw = response.content[0].text
        except Exception as exc:
            return RefineResult(error=f"Anthropic API error: {exc}")
    else:
        if not _OPENAI_AVAILABLE:
            return RefineResult(error="openai package not installed.")
        try:
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": _REFINE_SYSTEM}] + messages,
                temperature=0.3,
                max_tokens=4096,
            )
            raw = response.choices[0].message.content or ""
        except Exception as exc:
            return RefineResult(error=f"OpenAI API error: {exc}")

    # ── Parse %%CHANGES%% block ───────────────────────────────────────────────
    import json as _json
    changed_phrases: list[str] = []
    changes_match = re.search(r"%%CHANGES%%\s*(\[.*?\])\s*%%END%%", raw, re.DOTALL)
    if changes_match:
        try:
            changed_phrases = _json.loads(changes_match.group(1))
        except Exception:
            changed_phrases = []
        latex_part = raw[: changes_match.start()].strip()
        after_end  = raw[changes_match.end():]
    else:
        latex_part = raw.strip()
        after_end  = ""

    # ── Parse %%SUMMARY%% ─────────────────────────────────────────────────────
    summary_match = re.search(r"%%SUMMARY%%\s*(.*)", after_end, re.DOTALL)
    assistant_message = summary_match.group(1).strip() if summary_match else "Changes applied."

    # Safety: ensure document tags present
    if _BEGIN_DOC not in latex_part:
        latex_part = _BEGIN_DOC + "\n" + latex_part
    if _END_DOC not in latex_part:
        latex_part = latex_part + "\n" + _END_DOC

    updated_tex = preamble + "\n" + latex_part

    return RefineResult(
        updated_tex=updated_tex,
        changed_phrases=changed_phrases,
        assistant_message=assistant_message,
    )
