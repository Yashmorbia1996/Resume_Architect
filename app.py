"""
app.py — ResumeArchitect
─────────────────────────────────────────────────────────────────────────────
A Streamlit app that provides a side-by-side PDF preview of your baseline
resume vs. a tailored version, with yellow highlight change-tracking,
strict one-page enforcement, and a clean Final Build export.

Run with:
    streamlit run app.py

Requirements:
    pdflatex must be on PATH  (TeX Live / MiKTeX)
    OPENAI_API_KEY  in .env or Streamlit secrets
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.compiler import compile_tex, build_final_pdf, page_count_from_log
from utils.llm      import tailor_resume, suggest_shorter_bullets, apply_bullet_suggestion, refine_resume_chat
from utils.differ   import inject_highlights, strip_highlights, count_highlights
from utils.scorer   import compute_match_score

# ─────────────────────────────────────────────────────────────────────────────
# Config & env
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv()

st.set_page_config(
    page_title="ResumeArchitect",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASELINE_PATH  = Path(__file__).parent / "baseline.tex"
OUTPUT_ROOT    = Path(__file__).parent / "output"
SESSION_CACHE  = Path(__file__).parent / "output" / ".session_cache.json"
OUTPUT_ROOT.mkdir(exist_ok=True)


# ── Session cache helpers ─────────────────────────────────────────────────────

_CACHE_KEYS = [
    "tailored_tex", "jd_text", "company_name",
    "baseline_match", "tailored_match", "gaps", "tailor_note",
]

def _save_session_cache():
    data = {k: st.session_state.get(k) for k in _CACHE_KEYS}
    try:
        SESSION_CACHE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

def _load_session_cache() -> dict:
    try:
        if SESSION_CACHE.exists():
            return json.loads(SESSION_CACHE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark sidebar, clean panels
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── global ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── sidebar ── */
[data-testid="stSidebar"] { background: #0f1117; }
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
[data-testid="stSidebar"] .stButton button {
    background: #2563eb; color: #fff; border-radius: 8px;
    width: 100%; font-weight: 600; margin-top: 4px;
}
[data-testid="stSidebar"] .stButton button:hover { background: #1d4ed8; }

/* ── preview panels ── */
.preview-panel {
    border: 1px solid #374151;
    border-radius: 10px;
    background: #1a1d27;
    padding: 12px;
    min-height: 880px;
}
.panel-title {
    font-size: 13px; font-weight: 700; letter-spacing: .05em;
    text-transform: uppercase; color: #9ca3af; margin-bottom: 8px;
}
.badge {
    display: inline-block;
    background: #fbbf24; color: #1f2937;
    font-size: 11px; font-weight: 700;
    padding: 2px 8px; border-radius: 999px;
    margin-left: 8px;
}
.badge-green {
    background: #22c55e; color: #fff;
}
.badge-red {
    background: #ef4444; color: #fff;
}
.badge-match-low  { background: #ef4444; color: #fff; }
.badge-match-mid  { background: #f59e0b; color: #1f2937; }
.badge-match-high { background: #22c55e; color: #fff; }

/* ── match score strip ── */
.score-strip {
    display: flex; align-items: center; gap: 20px;
    background: #1e293b; border-radius: 10px;
    padding: 14px 20px; margin: 8px 0 0 0;
}
.score-block { text-align: center; min-width: 120px; }
.score-label { font-size: 10px; font-weight: 700; letter-spacing: .08em;
               text-transform: uppercase; color: #6b7280; display: block; margin-bottom: 4px; }
.score-number { font-size: 28px; font-weight: 800; line-height: 1; }
.score-low  { color: #ef4444; }
.score-mid  { color: #f59e0b; }
.score-high { color: #22c55e; }
.score-na   { color: #4b5563; font-size: 20px; }
.score-arrow { font-size: 22px; color: #374151; flex: 1; text-align: center; }
.score-delta { font-size: 13px; font-weight: 700; margin-top: 2px; display: block; }
.score-delta-pos { color: #22c55e; }
.score-delta-neg { color: #ef4444; }

/* ── suggestion card ── */
.sug-card {
    background: #1e293b;
    border-left: 3px solid #fbbf24;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 13px;
}
.sug-original  { color: #9ca3af; text-decoration: line-through; }
.sug-new       { color: #86efac; font-weight: 600; }
.sug-reason    { color: #6b7280; font-size: 11px; font-style: italic; margin-top: 4px; }

/* ── chat panel ── */
.chat-wrap {
    background: #0f1117;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 16px 20px 8px 20px;
    margin-top: 8px;
}
.chat-label {
    font-size: 12px; font-weight: 700; letter-spacing: .07em;
    text-transform: uppercase; color: #6b7280; margin-bottom: 12px;
}

/* ── final build button ── */
div[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg,#22c55e,#16a34a) !important;
    color: #fff !important; font-size: 15px !important;
    font-weight: 700 !important; border-radius: 10px !important;
    padding: 10px 24px !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "baseline_tex":      "",
        "tailored_tex":      "",      # with \hl{} highlights
        "baseline_pdf":      None,    # bytes
        "tailored_pdf":      None,    # bytes
        "final_pdf":         None,    # bytes (no highlights)
        "final_pdf_path":    "",
        "page_count":        1,
        "suggestions":       [],      # list[BulletSuggestion]
        "jd_text":           "",
        "company_name":      "",
        "tailor_done":       False,
        "highlight_count":   0,
        "log_text":          "",
        "baseline_match":    None,   # int 0-100 or None
        "tailored_match":    None,   # int 0-100 or None
        "gaps":              [],     # list[str] — JD requirements not in resume
        "tailor_note":       "",     # str — LLM explanation of what was/wasn't changed
        "chat_history":      [],     # list[dict] — LLM message history
        "chat_display":      [],     # list[dict] — display messages {"role", "content"}
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Restore last session from disk (survives refresh) ────────────────────────
if not st.session_state.get("_cache_loaded"):
    _cache = _load_session_cache()
    if _cache.get("tailored_tex"):
        for k in _CACHE_KEYS:
            if _cache.get(k) is not None:
                st.session_state[k] = _cache[k]
        st.session_state["tailor_done"] = True
        # Recompile both PDFs from restored LaTeX
        if BASELINE_PATH.exists() and not st.session_state["baseline_tex"]:
            st.session_state["baseline_tex"] = BASELINE_PATH.read_text(encoding="utf-8")
    st.session_state["_cache_loaded"] = True


# ─────────────────────────────────────────────────────────────────────────────
# Helper: render PDF as scrollable iframe
# ─────────────────────────────────────────────────────────────────────────────

def _pdf_iframe(pdf_bytes: bytes, height: int = 840) -> str:
    b64 = base64.b64encode(pdf_bytes).decode()
    return (
        f'<iframe src="data:application/pdf;base64,{b64}" '
        f'width="100%" height="{height}px" '
        'style="border:none;border-radius:6px;"></iframe>'
    )


def _show_pdf(pdf_bytes: bytes | None, placeholder_msg: str, height: int = 840):
    if pdf_bytes:
        st.markdown(_pdf_iframe(pdf_bytes, height), unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div style="height:{height}px;display:flex;align-items:center;'
            f'justify-content:center;color:#6b7280;font-size:14px;">'
            f'{placeholder_msg}</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Helper: (re)compile LaTeX and update session state
# ─────────────────────────────────────────────────────────────────────────────

def _match_badge(score: int | None) -> str:
    if score is None:
        return ""
    cls = "badge-match-high" if score >= 70 else ("badge-match-mid" if score >= 50 else "badge-match-low")
    return f'<span class="badge {cls}">{score}% match</span>'


def _recompile_tailored():
    tex = st.session_state["tailored_tex"]
    if not tex:
        return
    pdf, log, pages = compile_tex(tex, job_name="tailored_preview")
    st.session_state["tailored_pdf"]    = pdf
    st.session_state["page_count"]      = pages
    st.session_state["log_text"]        = log
    st.session_state["highlight_count"] = count_highlights(tex)


def _recompile_baseline():
    tex = st.session_state["baseline_tex"]
    if not tex:
        return
    pdf, log, _ = compile_tex(tex, job_name="baseline_preview")
    st.session_state["baseline_pdf"] = pdf
    if pdf is None:
        st.session_state["log_text"] = log


def _recompile_both_if_needed():
    """Compile baseline + tailored if PDFs are missing (e.g. after page refresh)."""
    if not st.session_state["baseline_pdf"] and st.session_state["baseline_tex"]:
        _recompile_baseline()
    if not st.session_state["tailored_pdf"] and st.session_state["tailored_tex"]:
        _recompile_tailored()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/resume.png", width=56)
    st.title("ResumeArchitect")
    st.caption("One-page · LaTeX · AI-tailored")
    st.divider()

    # ── Model selection ───────────────────────────────────────────────────────
    _MODEL_OPTIONS = [
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
        "gpt-4o",
        "gpt-4o-mini",
    ]
    model_choice = st.selectbox("Model", _MODEL_OPTIONS, index=0)

    # ── API Key ──────────────────────────────────────────────────────────────
    _is_claude_model = model_choice.startswith("claude")
    if _is_claude_model:
        api_key = st.text_input(
            "Anthropic API Key",
            value=os.getenv("ANTHROPIC_API_KEY", ""),
            type="password",
            help="Get yours at console.anthropic.com",
        )
    else:
        api_key = st.text_input(
            "OpenAI API Key",
            value=os.getenv("OPENAI_API_KEY", ""),
            type="password",
            help="Your key is never stored — only used for this session.",
        )

    st.divider()

    # ── Baseline upload ───────────────────────────────────────────────────────
    st.markdown("**① Load Baseline**")
    uploaded = st.file_uploader(
        "Upload your baseline.tex",
        type=["tex"],
        help="Or place baseline.tex next to app.py",
    )

    if uploaded:
        st.session_state["baseline_tex"] = uploaded.read().decode("utf-8")
        _recompile_baseline()
        st.success("Baseline loaded ✓")
    elif BASELINE_PATH.exists() and not st.session_state["baseline_tex"]:
        st.session_state["baseline_tex"] = BASELINE_PATH.read_text(encoding="utf-8")
        _recompile_baseline()

    # Recompile from cache if PDFs were lost on refresh
    _recompile_both_if_needed()

    st.divider()

    # ── Company name (for export) ─────────────────────────────────────────────
    st.markdown("**② Company Name**")
    st.session_state["company_name"] = st.text_input(
        "Company (used for file naming)",
        value=st.session_state["company_name"],
        placeholder="e.g. Anthropic",
    )

    st.divider()

    # ── Debug log toggle ──────────────────────────────────────────────────────
    show_log = st.toggle("Show pdflatex log", value=False)

    st.divider()
    st.caption("© 2025 Yash Morbia · ResumeArchitect")


# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("## 📄 ResumeArchitect — Side-by-Side Tailoring")

# ── JD input ─────────────────────────────────────────────────────────────────
jd_col, btn_col = st.columns([4, 1])

with jd_col:
    st.session_state["jd_text"] = st.text_area(
        "Paste Job Description",
        value=st.session_state["jd_text"],
        height=180,
        placeholder="Paste the full job description here…",
        label_visibility="collapsed",
    )

with btn_col:
    st.markdown("<br/>", unsafe_allow_html=True)
    tailor_clicked = st.button(
        "✨ Tailor Resume",
        use_container_width=True,
        disabled=(
            not st.session_state["baseline_tex"]
            or not st.session_state["jd_text"].strip()
            or not api_key
        ),
    )

# ── Live match score strip ────────────────────────────────────────────────────
jd_ready = bool(st.session_state["baseline_tex"] and st.session_state["jd_text"].strip())

if jd_ready:
    baseline_score = compute_match_score(
        st.session_state["baseline_tex"], st.session_state["jd_text"]
    )
    st.session_state["baseline_match"] = baseline_score
else:
    baseline_score = None

tailored_score = st.session_state["tailored_match"]


def _score_html(score: int | None) -> str:
    if score is None:
        return '<span class="score-number score-na">—</span>'
    cls = "score-high" if score >= 70 else ("score-mid" if score >= 50 else "score-low")
    return f'<span class="score-number {cls}">{score}%</span>'


delta_html = ""
if baseline_score is not None and tailored_score is not None:
    delta = tailored_score - baseline_score
    sign = "+" if delta >= 0 else ""
    dcls = "score-delta-pos" if delta >= 0 else "score-delta-neg"
    delta_html = f'<span class="score-delta {dcls}">{sign}{delta}% vs baseline</span>'

st.markdown(
    f"""
    <div class="score-strip">
        <div class="score-block">
            <span class="score-label">Baseline Match</span>
            {_score_html(baseline_score)}
        </div>
        <div class="score-arrow">{"→" if tailored_score is not None else ""}</div>
        <div class="score-block">
            <span class="score-label">After Tailoring</span>
            {_score_html(tailored_score)}
            {delta_html}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Tailoring logic (triggered by button)
# ─────────────────────────────────────────────────────────────────────────────

if tailor_clicked:
    with st.spinner("Calling LLM to tailor your resume…"):
        result = tailor_resume(
            baseline_tex=st.session_state["baseline_tex"],
            jd_text=st.session_state["jd_text"],
            api_key=api_key,
            model=model_choice,
        )

    if result.error:
        st.error(f"LLM error: {result.error}")
    else:
        # Inject \hl{} highlights
        from utils.llm import split_preamble_body
        try:
            base_preamble, base_body = split_preamble_body(st.session_state["baseline_tex"])
            _,              tail_body = split_preamble_body(result.full_tex)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        highlighted_body = inject_highlights(
            base_body, tail_body, result.changed_phrases
        )
        st.session_state["tailored_tex"] = result.preamble + "\n" + highlighted_body

        with st.spinner("Compiling highlighted preview…"):
            _recompile_tailored()

        st.session_state["tailor_done"] = True
        st.session_state["suggestions"] = []
        st.session_state["chat_history"] = []
        st.session_state["chat_display"] = []
        st.session_state["gaps"]         = result.gaps
        st.session_state["tailor_note"]  = result.note

        # Compute tailored match score
        st.session_state["tailored_match"] = compute_match_score(
            result.full_tex, st.session_state["jd_text"]
        )

        _save_session_cache()

        # If page > 1, immediately request shorter bullets
        if st.session_state["page_count"] > 1:
            with st.spinner("Page overflow detected — fetching concise alternatives…"):
                sugs = suggest_shorter_bullets(
                    result.full_tex, api_key=api_key, model=model_choice
                )
            st.session_state["suggestions"] = sugs
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Two-column preview
# ─────────────────────────────────────────────────────────────────────────────

left_col, right_col = st.columns(2, gap="medium")

with left_col:
    baseline_match_badge = _match_badge(st.session_state["baseline_match"])
    st.markdown(
        f'<div class="panel-title">BASELINE{baseline_match_badge}</div>',
        unsafe_allow_html=True,
    )
    _show_pdf(
        st.session_state["baseline_pdf"],
        "Upload your baseline.tex to see the preview here.",
    )

with right_col:
    # Status badge for page count + highlight count + match score
    page_n = st.session_state["page_count"]
    hl_n   = st.session_state["highlight_count"]
    page_badge_cls  = "badge-green" if page_n <= 1 else "badge-red"
    page_badge_text = f"{page_n} page{'s' if page_n != 1 else ''}"
    tailored_match_badge = _match_badge(st.session_state["tailored_match"])

    st.markdown(
        f'<div class="panel-title">'
        f'TAILORED'
        f'<span class="badge {page_badge_cls}">{page_badge_text}</span>'
        f'{"<span class=badge>" + str(hl_n) + " changes</span>" if hl_n else ""}'
        f'{tailored_match_badge}'
        f'</div>',
        unsafe_allow_html=True,
    )
    _show_pdf(
        st.session_state["tailored_pdf"],
        "Tailored preview will appear here after you click ✨ Tailor Resume.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Gap analysis panel (shown after tailoring)
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state["tailor_done"]:
    note  = st.session_state.get("tailor_note", "")
    gaps  = st.session_state.get("gaps", [])

    if note or gaps:
        st.divider()
        gap_left, gap_right = st.columns([3, 2], gap="medium")

        with gap_left:
            if note:
                st.markdown("**What was changed & why**")
                st.info(note, icon="💡")

        with gap_right:
            if gaps:
                st.markdown("**Skills you don't have for this role**")
                for g in gaps:
                    st.markdown(
                        f'<div style="background:#1e293b;border-left:3px solid #ef4444;'
                        f'border-radius:6px;padding:6px 12px;margin-bottom:6px;'
                        f'font-size:13px;color:#f87171;">'
                        f'✗ {g}</div>',
                        unsafe_allow_html=True,
                    )
                st.caption("These were intentionally left out — they are not in your baseline.")


# ─────────────────────────────────────────────────────────────────────────────
# Refinement chat (visible after tailoring)
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state["tailor_done"]:
    st.divider()
    st.markdown("### 💬 Refine with AI")
    st.caption("Not happy with a change? Tell the AI what to fix — it updates the resume live.")

    # Display conversation history
    for msg in st.session_state["chat_display"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("e.g. 'Revert the professional summary' or 'Make the NIRA bullet shorter'")

    if user_input:
        # Show user message immediately
        st.session_state["chat_display"].append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Updating resume…"):
                refine = refine_resume_chat(
                    baseline_tex=st.session_state["baseline_tex"],
                    current_tailored_tex=st.session_state["tailored_tex"],
                    jd_text=st.session_state["jd_text"],
                    chat_history=st.session_state["chat_history"],
                    user_message=user_input,
                    api_key=api_key,
                    model=model_choice,
                )

            if refine.error:
                st.error(refine.error)
            else:
                # Update resume and recompile
                from utils.llm import split_preamble_body
                try:
                    base_preamble, base_body = split_preamble_body(st.session_state["baseline_tex"])
                    _, new_body = split_preamble_body(refine.updated_tex)
                except ValueError:
                    new_body = None

                if new_body:
                    highlighted_body = inject_highlights(
                        base_body, new_body, refine.changed_phrases
                    )
                    st.session_state["tailored_tex"] = base_preamble + "\n" + highlighted_body
                else:
                    st.session_state["tailored_tex"] = refine.updated_tex

                with st.spinner("Recompiling…"):
                    _recompile_tailored()

                # Update match score and persist
                st.session_state["tailored_match"] = compute_match_score(
                    refine.updated_tex, st.session_state["jd_text"]
                )

                st.markdown(refine.assistant_message)

                # Store in LLM history (compact — just instruction + confirmation)
                st.session_state["chat_history"].append(
                    {"role": "user", "content": user_input}
                )
                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": refine.assistant_message}
                )
                st.session_state["chat_display"].append(
                    {"role": "assistant", "content": refine.assistant_message}
                )
                _save_session_cache()

        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Page-overflow suggestions panel
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state["suggestions"]:
    st.divider()
    st.markdown(
        "### ⚠️ One-Page Overflow — Concise Alternatives",
        help="Approve suggestions below to trim your resume back to one page.",
    )
    st.caption(
        f"The tailored resume compiled to **{st.session_state['page_count']} pages**. "
        "Approving the suggestions below will shorten the affected bullets and "
        "re-compile automatically."
    )

    for idx, sug in enumerate(st.session_state["suggestions"]):
        with st.container():
            st.markdown(
                f'<div class="sug-card">'
                f'<div class="sug-original">Original: {sug.original[:120]}{"…" if len(sug.original)>120 else ""}</div>'
                f'<div class="sug-new">Suggestion: {sug.suggestion}</div>'
                f'<div class="sug-reason">Reason: {sug.reason}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            approve_col, reject_col, _ = st.columns([1, 1, 5])
            with approve_col:
                if st.button("✅ Approve", key=f"approve_{idx}"):
                    st.session_state["tailored_tex"] = apply_bullet_suggestion(
                        st.session_state["tailored_tex"],
                        sug.original,
                        sug.suggestion,
                    )
                    # Remove this suggestion from the list
                    st.session_state["suggestions"].pop(idx)
                    with st.spinner("Re-compiling…"):
                        _recompile_tailored()
                    st.rerun()
            with reject_col:
                if st.button("❌ Skip", key=f"reject_{idx}"):
                    st.session_state["suggestions"].pop(idx)
                    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Final Build section
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state["tailor_done"]:
    st.divider()
    build_col, dl_col, _ = st.columns([2, 2, 4])

    company = st.session_state["company_name"].strip() or "Company"

    with build_col:
        if st.button(
            "🏗️ Final Build — Clean PDF",
            type="primary",
            use_container_width=True,
            disabled=(st.session_state["page_count"] > 1),
            help=(
                "Strips all \\hl{} markers and compiles the production PDF."
                if st.session_state["page_count"] == 1
                else "Fix page overflow first before exporting."
            ),
        ):
            with st.spinner("Building clean production PDF…"):
                pdf_bytes, dest = build_final_pdf(
                    tex_source=st.session_state["tailored_tex"],
                    company_name=company,
                    output_root=str(OUTPUT_ROOT),
                )
            if pdf_bytes:
                st.session_state["final_pdf"]      = pdf_bytes
                st.session_state["final_pdf_path"] = dest
                st.success(f"PDF saved → `{dest}`")
                st.rerun()
            else:
                st.error("pdflatex compilation failed. Check the log below.")

    with dl_col:
        if st.session_state["final_pdf"]:
            st.download_button(
                label="⬇️ Download Final PDF",
                data=st.session_state["final_pdf"],
                file_name=f"YashMorbia_resume_{company}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    # Warn if page > 1 and build disabled
    if st.session_state["page_count"] > 1:
        st.warning(
            "⚠️ The tailored resume is still more than one page. "
            "Approve the concise alternatives above before running Final Build.",
            icon="📏",
        )


# ─────────────────────────────────────────────────────────────────────────────
# pdflatex log expander
# ─────────────────────────────────────────────────────────────────────────────

if show_log and st.session_state["log_text"]:
    with st.expander("pdflatex log", expanded=False):
        st.code(st.session_state["log_text"], language="text")
