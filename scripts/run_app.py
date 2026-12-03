"""Gate 7: local review app (decision-support prototype, not legal advice).

  .venv/bin/python -I scripts/run_app.py            # then open http://127.0.0.1:8765
Binds to 127.0.0.1 only. No contract text is written to disk or to the log.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.app.pipeline import MAX_CHARS, Analyzer  # noqa: E402
from contractlens.export.records import apply_review, to_csv  # noqa: E402
from contractlens.vigilance.service import VigilanceService  # noqa: E402
from contractlens.ingest.pdf import PdfError, extract_pdf_text, pages_for  # noqa: E402

PAGE_FILE = ROOT / "src/contractlens/app/static/index.html"
ANALYZER: Analyzer | None = None
VIGILANCE = VigilanceService()
LOCK = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):  # never log bodies; method, path and status only
        sys.stderr.write(f"{self.command} {self.path} {a[1] if len(a) > 1 else ''}\n")

    def _send(self, code, body: bytes, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")  # re-read so page edits show on reload
        elif self.path == "/api/info":
            self._send(200, json.dumps({"categories": ANALYZER.cats, "vigilance": {"clause_types": ["cap_on_liability", "termination_for_convenience"], "adapter": VIGILANCE.adapter_available()}, "max_chars": MAX_CHARS,
                                        "config_sha256": ANALYZER.cfg_hash}).encode())
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > (42_000_000 if self.path == "/api/analyze_pdf" else 8_000_000):   # base64 of a 30 MB PDF
                raise ValueError("request too large")
            body = json.loads(self.rfile.read(n))
            if self.path == "/api/analyze":
                with LOCK:
                    rec = ANALYZER.analyze(body["text"], body.get("categories"), body.get("label") or "pasted text")
                self._send(200, json.dumps(rec).encode())
            elif self.path == "/api/vigilance":
                if not isinstance(body.get("spans"), list):
                    raise ValueError("spans must be a list of evidence texts")
                with LOCK:
                    res = VIGILANCE.run(body.get("method", "template"), body.get("clause_type", ""), body["spans"], ANALYZER)
                self._send(200, json.dumps(res).encode())
            elif self.path == "/api/analyze_pdf":
                try:
                    data = base64.b64decode(body["pdf_base64"], validate=True)
                except (binascii.Error, TypeError) as e:
                    raise ValueError("the PDF upload is not valid base64") from e
                pdf = extract_pdf_text(data)
                if not pdf.text.strip():
                    raise PdfError(pdf.warnings[0] if pdf.warnings else "no text could be extracted")
                with LOCK:
                    rec = ANALYZER.analyze(pdf.text, body.get("categories"), body.get("label") or "uploaded PDF")
                rec["warnings"] = pdf.warnings + rec.get("warnings", [])
                rec["metadata"]["source"] = {"type": "pdf", "pages": pdf.n_pages, "page_starts": pdf.page_starts,
                                             "extractor": "pdftotext -layout (poppler)", "quality": pdf.stats}
                for f in rec["findings"]:
                    f["evidence_pages"] = pages_for(f["evidence_spans"], pdf.page_starts)
                self._send(200, json.dumps({"record": rec, "text": pdf.text}).encode())
            elif self.path == "/api/export":
                rec = apply_review(body["record"], body["review"], body["text"])
                rec.pop("warnings", None)
                src = rec.get("metadata", {}).get("source")
                if src and src.get("type") == "pdf":          # reviewer edits may have moved the evidence
                    for f in rec["findings"]:
                        f["evidence_pages"] = pages_for(f["evidence_spans"], src["page_starts"])
                if body.get("format") == "csv":
                    self._send(200, to_csv(rec).encode(), "text/csv; charset=utf-8",
                               {"Content-Disposition": 'attachment; filename="contractlens_review.csv"'})
                else:
                    self._send(200, json.dumps(rec, indent=2).encode(), "application/json",
                               {"Content-Disposition": 'attachment; filename="contractlens_review.json"'})
            else:
                self._send(404, b'{"error":"not found"}')
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            self._send(400, json.dumps({"error": str(e)}).encode())
        except Exception as e:  # noqa: BLE001
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())


def main():
    global ANALYZER, LOCK
    import threading
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--config", default=None, help="frozen config (default: the newest frozen config, v3 when present)")
    a = ap.parse_args()
    LOCK = threading.Lock()
    print("loading model (checks the config and checkpoint hashes)...", flush=True)
    ANALYZER = Analyzer(device="cpu" if a.cpu else None, config_path=a.config)
    print(f"ready on http://127.0.0.1:{a.port}  (device {ANALYZER.dev})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
