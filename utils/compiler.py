"""
utils/compiler.py
─────────────────────────────────────────────────────────────────────────────
Handles all LaTeX → PDF compilation via pdflatex subprocess calls.

Responsibilities
────────────────
• compile_tex(tex_source, job_name, output_dir) → (pdf_bytes | None, log_str, page_count)
• strip_highlights(tex_source) → tex_source without \hl{...} wrappers
• page_count_from_log(log_str) → int
• is_one_page(tex_source, job_name, output_dir) → bool
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compile_tex(
    tex_source: str,
    job_name: str = "resume",
    output_dir: Optional[str] = None,
    runs: int = 2,
) -> tuple[Optional[bytes], str, int]:
    """
    Compile *tex_source* with pdflatex and return
    ``(pdf_bytes, full_log, page_count)``.

    Parameters
    ----------
    tex_source : str
        Complete LaTeX document (preamble + body).
    job_name : str
        Base name for the output PDF (no extension).
    output_dir : str | None
        Directory where the final PDF lands.
        Defaults to the system temp directory.
    runs : int
        Number of pdflatex passes (2 recommended for references).

    Returns
    -------
    pdf_bytes : bytes | None
        Raw PDF bytes on success, ``None`` on failure.
    log : str
        Full pdflatex log (useful for debugging).
    page_count : int
        Number of pages detected from the log (0 on failure).
    """
    tex_source = _patch_missing_packages(tex_source)

    with tempfile.TemporaryDirectory(prefix="resume_compile_") as tmpdir:
        tex_path = Path(tmpdir) / f"{job_name}.tex"
        tex_path.write_text(tex_source, encoding="utf-8")

        pdflatex_exe = _find_pdflatex()
        log_parts: list[str] = []
        for _ in range(runs):
            result = subprocess.run(
                [
                    pdflatex_exe,
                    "-interaction=nonstopmode",
                    f"-jobname={job_name}",
                    str(tex_path),
                ],
                capture_output=True,
                text=True,
                cwd=tmpdir,
            )
            log_parts.append(result.stdout)

        full_log = "\n".join(log_parts)
        pdf_src = Path(tmpdir) / f"{job_name}.pdf"

        # Treat missing PDF as hard failure; non-zero exit with a PDF = recoverable LaTeX warnings
        if not pdf_src.exists():
            return None, full_log, 0

        pdf_bytes = pdf_src.read_bytes()
        pages = page_count_from_log(full_log)

        # Optionally persist the PDF outside the temp dir
        if output_dir:
            dest_dir = Path(output_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{job_name}.pdf"
            dest.write_bytes(pdf_bytes)

        return pdf_bytes, full_log, pages


def strip_highlights(tex_source: str) -> str:
    """
    Remove all ``\\hl{...}`` wrappers inserted during preview, leaving
    the inner content intact.  Safe to call even when no highlights exist.

    Example
    -------
    ``\\hl{Machine Learning}`` → ``Machine Learning``
    """
    # Handles nested braces up to depth 3 (sufficient for resume bullet text)
    pattern = re.compile(r"\\hl\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
    prev = None
    result = tex_source
    while prev != result:          # keep replacing until no more matches
        prev = result
        result = pattern.sub(r"\1", result)
    return result


def page_count_from_log(log: str) -> int:
    """
    Parse the pdflatex log to find the number of pages produced.
    Falls back to 1 if the pattern isn't found.
    """
    match = re.search(r"Output written on .+?\((\d+) page", log)
    if match:
        return int(match.group(1))
    # secondary heuristic: count AUX page markers
    markers = re.findall(r"\[(\d+)\]", log)
    if markers:
        return max(int(m) for m in markers)
    return 1


def is_one_page(
    tex_source: str,
    job_name: str = "check",
    output_dir: Optional[str] = None,
) -> bool:
    """
    Quick helper: compile and return True iff the output is exactly 1 page.
    """
    _, log, pages = compile_tex(tex_source, job_name=job_name, output_dir=output_dir)
    return pages == 1


def build_final_pdf(
    tex_source: str,
    company_name: str,
    output_root: str = ".",
) -> tuple[Optional[bytes], str]:
    """
    Produce the production PDF:
      1. Strip all \\hl{} highlight markers.
      2. Compile twice for stable output.
      3. Save to ``<output_root>/<company_name>/YashMorbia_resume_<company_name>.pdf``.

    Returns ``(pdf_bytes, destination_path_str)``.
    """
    clean_source = strip_highlights(tex_source)
    job_name = f"YashMorbia_resume_{company_name}"
    dest_dir = str(Path(output_root) / company_name)

    pdf_bytes, log, pages = compile_tex(
        clean_source, job_name=job_name, output_dir=dest_dir
    )
    dest_path = str(Path(dest_dir) / f"{job_name}.pdf") if pdf_bytes else ""
    return pdf_bytes, dest_path


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _patch_missing_packages(tex: str) -> str:
    """
    Fix common in-memory issues before handing source to pdflatex.
    Never writes to the source file on disk.

    Patches applied:
      A. \\hl{} present (tailored preview) but soul not in preamble:
            → inject \\usepackage{soul} + override \\ul to use \\underline
              (soul defines \\ul with vertical struts that push 1-page resumes
              to 2 pages; the override keeps \\ul lightweight while keeping
              \\hl{} yellow-highlight working)

      B. \\ul{} present but no soul/ulem/\\ul definition anywhere:
            → inject lightweight \\providecommand{\\ul}[1]{\\underline{#1}}
              (baseline compilation — no \\hl{}, no soul, no strut overhead)
    """
    begin = tex.find(r"\begin{document}")
    if begin == -1:
        return tex
    preamble = tex[:begin]

    has_hl  = bool(re.search(r"\\hl\{", tex))
    has_ul  = bool(re.search(r"\\ul\{", tex))
    has_soul = bool(re.search(r"\\usepackage.*\b(soul|ulem)\b", preamble))
    has_ul_def = bool(re.search(r"\\(provide|new)command\s*\{?\\ul\}?", preamble))

    inject = ""
    if has_hl and not has_soul:
        # Need soul for \hl{} highlighting; override soul's \ul to avoid struts
        inject = "\\usepackage{soul}\n\\renewcommand{\\ul}[1]{\\underline{#1}}\n"
    elif has_ul and not has_soul and not has_ul_def:
        # Baseline: lightweight \ul with no soul overhead
        inject = "\\providecommand{\\ul}[1]{\\underline{#1}}\n"

    if inject:
        tex = tex[:begin] + inject + tex[begin:]

    return tex


_WINDOWS_MIKTEX_PATHS = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64",
    Path("C:/Program Files/MiKTeX/miktex/bin/x64"),
    Path("C:/Program Files (x86)/MiKTeX/miktex/bin"),
]


def _find_pdflatex() -> str:
    """Return the pdflatex executable path, searching known Windows MiKTeX locations as fallback."""
    on_path = shutil.which("pdflatex")
    if on_path:
        return on_path
    for candidate in _WINDOWS_MIKTEX_PATHS:
        exe = candidate / "pdflatex.exe"
        if exe.exists():
            return str(exe)
    return "pdflatex"  # last resort — will raise FileNotFoundError with a clear message


def _pdflatex_available() -> bool:
    found = _find_pdflatex()
    return found != "pdflatex" or shutil.which("pdflatex") is not None


if not _pdflatex_available():
    import warnings
    warnings.warn(
        "pdflatex not found on PATH. Install TeX Live or MiKTeX and ensure "
        "pdflatex is accessible from the terminal.",
        RuntimeWarning,
        stacklevel=2,
    )
