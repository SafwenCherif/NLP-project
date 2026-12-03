"""HTTP route /api/analyze_pdf with a stub analyzer (no model needed)."""
import base64
import importlib.util
import json
import shutil
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(not (shutil.which("pdftotext") and shutil.which("pdfinfo")), reason="poppler missing")
from test_pdf import PAGE1, PAGE2, long_page, make_pdf  # noqa: E402


class Stub:
    cats = ["governing_law"]
    cfg_hash = "x" * 64

    def analyze(self, text, categories=None, label="t"):
        a = text.index("governed by")
        b = a + len("governed by the laws of the State of New York")
        return {"contract_title": label, "findings": [{
            "clause_type": "governing_law", "clause_label": "Governing Law", "status": "present",
            "evidence_spans": [{"text": text[a:b], "start_char": a, "end_char": b}], "confidence": 0.9,
            "review_required": False}], "warnings": [], "metadata": {"config_sha256": "x", "contract_text_stored": False}}


@pytest.fixture(scope="module")
def server():
    spec = importlib.util.spec_from_file_location("run_app", ROOT / "scripts/run_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ANALYZER, mod.LOCK = Stub(), threading.Lock()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(base, path, payload):
    req = urllib.request.Request(base + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def b64(b):
    return base64.b64encode(b).decode()


def test_pdf_analysis_returns_text_pages_and_valid_offsets(server):
    code, r = post(server, "/api/analyze_pdf", {"pdf_base64": b64(make_pdf([long_page(PAGE1), long_page(PAGE2)])), "label": "a.pdf"})
    assert code == 200
    rec, text = r["record"], r["text"]
    sp = rec["findings"][0]["evidence_spans"][0]
    assert text[sp["start_char"]:sp["end_char"]] == sp["text"]
    assert rec["findings"][0]["evidence_pages"] == [1]
    assert rec["metadata"]["source"]["type"] == "pdf" and rec["metadata"]["source"]["pages"] == 2


def test_scanned_and_invalid_inputs_are_refused(server):
    code, r = post(server, "/api/analyze_pdf", {"pdf_base64": b64(make_pdf([[""]]))})
    assert code == 400 and "scanned" in r["error"]
    assert post(server, "/api/analyze_pdf", {"pdf_base64": b64(b"plain text")})[0] == 400
    assert post(server, "/api/analyze_pdf", {"pdf_base64": "***not base64***"})[0] == 400


def test_export_recomputes_pages(server):
    pdf = make_pdf([long_page(PAGE1), long_page(PAGE2)])
    _, r = post(server, "/api/analyze_pdf", {"pdf_base64": b64(pdf)})
    rec, text = r["record"], r["text"]
    i = text.index("expires on December")
    review = {"governing_law": {"final_status": "present", "spans": [{"text": text[i:i + 12], "start_char": i, "end_char": i + 12}]}}
    code, out = post(server, "/api/export", {"record": rec, "review": review, "text": text})
    assert code == 200 and out["findings"][0]["evidence_pages"] == [2]
    assert out["findings"][0]["reviewer_decision"] == "corrected"
