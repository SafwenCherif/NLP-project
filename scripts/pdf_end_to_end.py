"""Part B1/B2: end-to-end check of the frozen system on text extracted from the PDFs of VALIDATION contracts.

  .venv/bin/python -I scripts/pdf_end_to_end.py [--config configs/final_config_v3.json] [--limit N]

For every validation contract: extract the PDF text (pdftotext -layout), run the app pipeline (same code as the
review app) on it, take the hard decision (best margin >= tau), map predicted spans back to the labelled JSON text
with the word alignment, and score presence and spans against the validation gold labels. The same frozen settings
are used; nothing is tuned. Test contracts are never read. Writes reports/pdf_end_to_end_val.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.app.pipeline import Analyzer  # noqa: E402
from contractlens.evaluate.metrics import CatCounts, summarise, tally  # noqa: E402
from contractlens.ingest.align import align  # noqa: E402
from contractlens.ingest.pdf import extract_pdf_text  # noqa: E402
from contractlens.export.records import CLAUSE_IDS  # noqa: E402
from contractlens.io.loaders import load_split  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    an = Analyzer(config_path=a.config)
    titles, contexts, _, gold = load_split("val")
    if a.limit:
        titles = titles[:a.limit]
    pdfs = {}
    for d, _, fs in os.walk(ROOT / "data/raw/huggingface/CUAD_v1/full_contract_pdf"):
        for f in fs:
            pdfs[os.path.splitext(f)[0]] = os.path.join(d, f)
    counts = {c: CatCounts() for c in an.cats}
    unmapped = mapped = 0
    t0 = time.time()
    done = []
    for i, t in enumerate(titles):
        if t not in pdfs:
            continue
        pdf = extract_pdf_text(pdfs[t])
        rec = an.analyze(pdf.text, label=t)
        back = align(pdf.text, contexts[t])          # PDF text -> labelled JSON text
        for f in rec["findings"]:
            cat = f["clause_label"]
            hard = f["best_margin"] is not None and f["best_margin"] >= an.D["tau_present_per_category"][cat]
            spans_pdf = f["evidence_spans"] or ([f["candidate_span"]] if f["candidate_span"] else [])
            spans = []
            if hard:
                for s in spans_pdf:
                    s0, e0, _, ok = back.map_span(s["start_char"], s["end_char"], min_coverage=0.5)
                    if s0 is None:
                        unmapped += 1
                        continue
                    mapped += 1
                    spans.append({"text": contexts[t][s0:e0], "start_char": s0, "end_char": e0})
            g = [{"text": x["text"], "start_char": x["start"], "end_char": x["end"]} for x in gold.get((t, cat), [])]
            tally(counts[cat], "present" if hard else "absent", spans, g, contexts[t])
        done.append(t)
        print(i + 1, len(titles), f"{time.time() - t0:.0f}s", flush=True)
    per = {c: summarise(counts[c]) for c in an.cats}
    out = {"config": an.config_path, "contracts": len(done), "spans_mapped_to_json": mapped, "spans_unmappable": unmapped,
           "per_category": per,
           "macro_presence_f1": round(sum(v["presence"]["f1"] for v in per.values()) / len(per), 4),
           "macro_span_f1": round(sum(v["spans"]["f1"] for v in per.values()) / len(per), 4),
           "note": "validation contracts, text from PDF, frozen settings, hard decision; span scores are computed after mapping the PDF offsets to the JSON text (display/measurement only)"}
    (ROOT / "reports/pdf_end_to_end_val.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_category"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
