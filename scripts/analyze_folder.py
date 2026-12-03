"""Batch mode: analyse .txt contracts without the web UI.

  .venv/bin/python -I scripts/analyze_folder.py --input my_contracts/ --out results/
  .venv/bin/python -I scripts/analyze_folder.py --input one.txt --out results/ --categories "Governing Law"

Writes one <name>.json per contract (the same record the app returns; no contract text) and a
summary.csv with one row per finding. Contract text stays in memory. Needs the GPU free (or --cpu).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.app.pipeline import Analyzer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="a .txt file or a folder (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    src = Path(a.input)
    files = [src] if src.is_file() else sorted(src.rglob("*.txt"))
    if not files:
        print("no .txt files found", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    an = Analyzer(device="cpu" if a.cpu else None, config_path=a.config)
    rows, failed = [], []
    for i, f in enumerate(files, 1):
        try:
            text = f.read_text(encoding="utf-8")
            rec = an.analyze(text, a.categories, label=f.name)
        except (ValueError, UnicodeDecodeError) as e:
            failed.append((f.name, str(e)))
            print(f"[{i}/{len(files)}] {f.name}: SKIPPED ({e})", flush=True)
            continue
        (out / f"{f.stem}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        for x in rec["findings"]:
            rows.append([f.name, x["clause_type"], x["status"], x["confidence"], x["review_required"],
                         len(x["evidence_spans"]), (x["evidence_spans"][0]["text"][:200].replace("\n", " ")
                                                    if x["evidence_spans"] else "")])
        print(f"[{i}/{len(files)}] {f.name}: " + ", ".join(f"{x['clause_label'][:4]}={x['status']}"
              for x in rec["findings"]), flush=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "clause_type", "status", "confidence", "review_required", "n_spans", "first_span_start_200_chars"])
        w.writerows(rows)
    print(f"done: {len(files) - len(failed)} analysed, {len(failed)} skipped -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
