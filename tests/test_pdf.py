"""PDF ingestion: text extraction, page numbers, quality warnings, alignment and span mapping.
Needs the poppler tools (pdftotext, pdfinfo); skipped when they are missing."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contractlens.ingest.align import align
from contractlens.ingest.pdf import PdfError, extract_pdf_text, pages_for

pytestmark = pytest.mark.skipif(not (shutil.which("pdftotext") and shutil.which("pdfinfo")), reason="poppler missing")


def make_pdf(pages: list[list[str]]) -> bytes:
    """Smallest valid PDF with Helvetica text: pages = list of pages, each a list of lines (ASCII, no parentheses)."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        content = "BT /F1 11 Tf 14 TL 50 740 Td " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
        c = content.encode()
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                    b"/Resources << /Font << /F1 3 0 R >> >> >>" % (len(objs) + 2))
        kids.append(len(objs))
        objs.append(b"<< /Length %d >>\nstream\n" % len(c) + c + b"\nendstream")
    objs[1] = b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % k for k in kids) + b"] /Count %d >>" % len(kids)
    out, offs = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for o in offs:
        out += b"%010d 00000 n \n" % o
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)
    return bytes(out)


PAGE1 = ["SERVICES AGREEMENT", "This Agreement shall be governed by the laws of the State of New York.",
         "Neither party may assign this Agreement without the prior written consent of the other party."]
PAGE2 = ["The initial term of this Agreement expires on December 31, 2030 and renews automatically.",
         "Each party shall keep all records for audit purposes and shall allow reasonable inspection."]


def long_page(lines):  # enough text per page to pass the scanned-document heuristic
    return lines * 4


def test_extract_text_and_pages():
    pdf = extract_pdf_text(make_pdf([long_page(PAGE1), long_page(PAGE2)]))
    assert pdf.n_pages == 2 and len(pdf.page_starts) == 2
    assert "governed by the laws of the State of New York" in pdf.text and "expires on December 31, 2030" in pdf.text
    off = pdf.text.index("expires on December 31")
    assert pdf.page_of(off) == 2 and pdf.page_of(pdf.text.index("SERVICES")) == 1
    assert pages_for([{"start_char": off, "end_char": off + 5}], pdf.page_starts) == [2]
    assert not pdf.warnings


def test_blank_pdf_warns_scanned():
    pdf = extract_pdf_text(make_pdf([[""]]))
    assert pdf.text.strip() == "" and any("scanned" in w for w in pdf.warnings)


def test_sparse_pdf_warns():
    pdf = extract_pdf_text(make_pdf([["Page number 1"]]))
    assert any("little text" in w for w in pdf.warnings)


def test_rejects_non_pdf_and_garbage():
    with pytest.raises(PdfError):
        extract_pdf_text(b"hello, this is text")
    with pytest.raises(PdfError):
        extract_pdf_text(b"%PDF-1.4\nnot really a pdf")


def test_alignment_identical_and_noisy():
    a = "This Agreement shall be governed by the laws of the State of New York. " * 5 + "Fees are due in 30 days."
    al = align(a, a.replace("  ", " ") + "\n\n")
    assert al.rate_a == 1.0
    s = a.index("governed")
    start, end, cov, ok = al.map_span(s, s + 40)
    assert ok and cov == 1.0 and a[s:s + 8] == "governed"
    noisy = a.replace("governed", "g0verned", 1)              # one OCR-like word error
    al2 = align(a, noisy)
    assert 0.9 < al2.rate_a < 1.0


def test_unmatched_span_is_not_reliable():
    a = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    b = "alpha beta   completely different words here   kappa"
    al = align(a, b)
    _, _, cov, ok = al.map_span(a.index("gamma"), a.index("kappa"))
    assert not ok and cov < 0.5
