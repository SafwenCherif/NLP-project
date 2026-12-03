"""PDF text extraction with the poppler `pdftotext` tool (system package poppler-utils; no Python PDF library).

The extracted text is the text the pipeline analyses; evidence offsets refer to it. Page numbers come
from the form-feed characters that pdftotext writes between pages. The module never writes the PDF or
its text to disk when given bytes (a temporary file is used only for the subprocess call and removed).
"""

from __future__ import annotations

import bisect
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field

MAX_PDF_BYTES = 30_000_000
MAX_PAGES = 400
TIMEOUT_S = 120


class PdfError(ValueError):
    """The file cannot be turned into text (not a PDF, encrypted, too large, empty)."""


@dataclass
class PdfText:
    text: str                       # extracted text with form feeds replaced by newlines (offsets stable)
    page_starts: list[int]          # character offset of the first character of every page
    n_pages: int
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def page_of(self, offset: int) -> int:
        """1-based page number of a character offset."""
        return bisect.bisect_right(self.page_starts, offset)


def _run(args: list[str], path: str) -> str:
    try:
        r = subprocess.run([*args, path, "-"], capture_output=True, timeout=TIMEOUT_S)
    except FileNotFoundError as e:
        raise PdfError("pdftotext is not installed (apt package poppler-utils)") from e
    except subprocess.TimeoutExpired as e:
        raise PdfError("PDF extraction timed out") from e
    if r.returncode != 0:
        msg = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise PdfError("cannot read this PDF: " + (msg[0] if msg else f"pdftotext exit code {r.returncode}"))
    return r.stdout.decode("utf-8", "replace")


def quality_warnings(text: str, n_pages: int) -> tuple[list[str], dict]:
    """Heuristics that flag scanned or garbled PDFs. Thresholds are deliberately simple and documented."""
    chars = len(text.strip())
    nonws = sum(not c.isspace() for c in text)          # layout mode pads with blanks: count real characters
    letters = sum(c.isalpha() for c in text)
    stats = {"characters": chars, "pages": n_pages,
             "nonblank_chars_per_page": round(nonws / max(1, n_pages)),
             "letter_fraction": round(letters / max(1, nonws), 3)}
    w: list[str] = []
    if chars == 0:
        w.append("No text could be extracted. This is probably a scanned PDF (images only); OCR is not supported.")
    elif nonws / max(1, n_pages) < 300:
        w.append("Very little text per page: parts of this PDF may be scanned images that were not read (OCR is not supported).")
    if nonws and letters / nonws < 0.4:
        w.append("The extracted text contains many non-letter characters; the PDF encoding may be damaged.")
    words = re.findall(r"[A-Za-z]{3,}", text[:50000])
    if nonws and len(words) < 20:
        w.append("Almost no readable words were found; the results are not meaningful.")
    return w, stats


def extract_pdf_text(data: bytes | str, layout: bool = True) -> PdfText:
    """data = PDF bytes or a path. Raises PdfError for unreadable input."""
    tmp = None
    try:
        if isinstance(data, (bytes, bytearray)):
            if len(data) > MAX_PDF_BYTES:
                raise PdfError(f"PDF larger than {MAX_PDF_BYTES // 1_000_000} MB")
            if not data.lstrip()[:5] == b"%PDF-":
                raise PdfError("this file is not a PDF")
            fd, tmp = tempfile.mkstemp(suffix=".pdf")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            path = tmp
        else:
            path = data
        info = subprocess.run(["pdfinfo", path], capture_output=True, timeout=30)
        m = re.search(rb"^Pages:\s+(\d+)", info.stdout, re.M)
        if info.returncode != 0 or not m:
            err = info.stderr.decode("utf-8", "replace").strip().splitlines()
            raise PdfError("cannot read this PDF: " + (err[0] if err else "no page count"))
        if re.search(rb"^Encrypted:\s+yes", info.stdout, re.M):
            raise PdfError("this PDF is encrypted; remove the password first")
        n_pages = int(m.group(1))
        if n_pages > MAX_PAGES:
            raise PdfError(f"PDF has {n_pages} pages (limit {MAX_PAGES})")
        raw = _run(["pdftotext", "-layout"] if layout else ["pdftotext"], path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    pages = raw.split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    starts, pos, parts = [], 0, []
    for p in pages:
        starts.append(pos)
        parts.append(p + "\n")          # the form feed becomes one newline: offsets of later pages are unchanged
        pos += len(p) + 1
    text = "".join(parts)
    warns, stats = quality_warnings(text, n_pages)
    return PdfText(text=text, page_starts=starts or [0], n_pages=n_pages, warnings=warns, stats=stats)


def pages_for(spans: list[dict], page_starts: list[int]) -> list[int]:
    """1-based page number of the first character of every span (for display and export)."""
    return [bisect.bisect_right(page_starts, s["start_char"]) for s in spans]
