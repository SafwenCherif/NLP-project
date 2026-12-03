"""Part B1: measure how well text extracted from the CUAD PDFs (pdftotext -layout) matches the labelled JSON text.

  .venv/bin/python -I scripts/align_pdfs.py [--limit N]

For every contract: extract the PDF text, align it word by word with the JSON context, and record the
alignment rates, the equality classes and quality warnings. For TRAIN and VALIDATION contracts only, also
map every gold span from the JSON text to the PDF text and count how many map reliably (coverage >= 0.8).
The test labels are never read here. PDFs are NOT a training source; this is a measurement only.
Writes reports/pdf_alignment.json and reports/pdf_alignment.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.ingest.align import align  # noqa: E402
from contractlens.ingest.pdf import PdfError, extract_pdf_text  # noqa: E402
from contractlens.io.loaders import PROC, jsonl  # noqa: E402

PDF_DIR = ROOT / "data/raw/huggingface/CUAD_v1/full_contract_pdf"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    split = json.loads((ROOT / "configs/splits/split_v1.json").read_text())
    part = {t: n for n in ("train", "val", "test") for t in split[f"{n}_titles"]}
    contexts = {r["contract_title"]: r["context"] for r in jsonl(PROC / "contexts.jsonl")}
    pdfs = {}
    for d, _, fs in os.walk(PDF_DIR):
        for f in fs:
            pdfs[os.path.splitext(f)[0]] = os.path.join(d, f)
    gold = {}
    for r in jsonl(PROC / "canonical_train_val.jsonl"):       # train + validation labels only
        gold.setdefault(r["contract_title"], []).extend(r["answer_spans"])
    titles = sorted(contexts)
    if a.limit:
        titles = titles[:a.limit]
    rows, span_tot = [], {"train": [0, 0], "val": [0, 0]}
    missing, errors = [], []
    t0 = time.time()
    for i, t in enumerate(titles):
        if t not in pdfs:
            missing.append(t)
            continue
        try:
            p = extract_pdf_text(pdfs[t])
        except PdfError as e:
            errors.append({"title": t, "error": str(e)})
            continue
        ctx = contexts[t]
        al = align(ctx, p.text)
        norm = lambda s: re.sub(r"\s+", " ", s).strip()
        row = {"title": t, "split": part.get(t, "merged_duplicate"), "pages": p.n_pages, "json_words": al.n_a, "pdf_words": al.n_b,
               "matched_words": al.matched, "rate_json": round(al.rate_a, 4), "rate_pdf": round(al.rate_b, 4),
               "equal_raw": ctx == p.text, "equal_whitespace": norm(ctx) == norm(p.text),
               "pdf_warnings": p.warnings, "nonblank_chars_per_page": p.stats["nonblank_chars_per_page"]}
        if part.get(t) in span_tot:
            ok = tot = 0
            for s in gold.get(t, []):
                m = al.map_span(s["start"], s["end"])
                tot += 1
                ok += bool(m[3])
            row["gold_spans"], row["gold_spans_reliable"] = tot, ok
            span_tot[part[t]][0] += ok
            span_tot[part[t]][1] += tot
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(i + 1, len(titles), f"{time.time() - t0:.0f}s", flush=True)
    rj = sorted(r["rate_json"] for r in rows)
    q = lambda v, f: v[int(f * (len(v) - 1))]
    summ = {"contracts": len(titles), "with_pdf": len(rows), "missing_pdf": missing, "extraction_errors": errors,
            "equal_raw": sum(r["equal_raw"] for r in rows), "equal_after_whitespace": sum(r["equal_whitespace"] for r in rows),
            "rate_json_min_p05_median_p95_max": [rj[0], q(rj, .05), statistics.median(rj), q(rj, .95), rj[-1]],
            "contracts_rate_ge_0.99": sum(x >= 0.99 for x in rj), "contracts_rate_ge_0.95": sum(x >= 0.95 for x in rj),
            "contracts_rate_lt_0.90": [r["title"] for r in rows if r["rate_json"] < 0.90],
            "pdf_warnings": sum(bool(r["pdf_warnings"]) for r in rows),
            "gold_spans_reliable_train": span_tot["train"], "gold_spans_reliable_val": span_tot["val"]}
    out = {"extractor": "pdftotext -layout (poppler)", "reliable_span_rule": "coverage >= 0.8 of the span's words matched, no jump over a gap",
           "summary": summ, "per_contract": rows}
    (ROOT / "reports/pdf_alignment.json").write_text(json.dumps(out, indent=1))
    low = sorted(rows, key=lambda r: r["rate_json"])[:15]
    L = ["# PDF text vs labelled JSON text (measurement)", "",
         "Script: `scripts/align_pdfs.py`. Extractor: `pdftotext -layout`. Alignment: word level (case and punctuation removed), difflib.", "",
         f"- Contracts with a PDF: {len(rows)} of {len(titles)}; extraction errors: {len(errors)}; missing: {len(missing)}",
         f"- Identical after whitespace normalisation: {summ['equal_after_whitespace']} (raw identical: {summ['equal_raw']})",
         f"- Share of JSON words found in the PDF text (min / 5% / median / 95% / max): {summ['rate_json_min_p05_median_p95_max']}",
         f"- Contracts with rate >= 0.99: {summ['contracts_rate_ge_0.99']}; >= 0.95: {summ['contracts_rate_ge_0.95']}; < 0.90: {len(summ['contracts_rate_lt_0.90'])}",
         f"- Gold spans (train / validation only) mapped reliably: train {span_tot['train'][0]} of {span_tot['train'][1]}, "
         f"validation {span_tot['val'][0]} of {span_tot['val'][1]}", "",
         "## Lowest-aligned contracts", "", "| Title | Split | Pages | Rate (JSON words) | Non-blank chars/page |", "|---|---|---:|---:|---:|"]
    for r in low:
        L.append(f"| {r['title'][:70]} | {r['split']} | {r['pages']} | {r['rate_json']} | {r['nonblank_chars_per_page']} |")
    (ROOT / "reports/pdf_alignment.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "contracts_rate_lt_0.90"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
