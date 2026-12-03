"""One-command smoke test of a working installation.

  .venv/bin/python -I scripts/smoke_check.py [--cpu] [--config configs/final_config_v3.json]

Checks, in order: frozen config and checkpoint hashes, model load, one analysis of a short invented
contract, the output record against schemas/review_record.schema.json (clause ids, statuses, exact
offsets), and that the contract text was not stored. Exit code 0 = everything passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TEXT = ("SERVICES AGREEMENT\n\nThis Agreement is entered into as of January 1, 2024 between Alpha Corp and Beta LLC.\n\n"
        "1. Term. This Agreement shall continue for three (3) years and shall renew automatically for successive "
        "one-year terms unless either party gives ninety (90) days written notice.\n\n"
        "2. Assignment. Neither party may assign this Agreement without the prior written consent of the other party.\n\n"
        "3. Liability. In no event shall either party's aggregate liability exceed the fees paid in the twelve months "
        "before the claim.\n\n4. Governing Law. This Agreement shall be governed by the laws of the State of New York.\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    from contractlens.app.pipeline import Analyzer
    from contractlens.export.records import CLAUSE_IDS, validate_record
    an = Analyzer(device="cpu" if a.cpu else None, config_path=a.config)
    print("config", an.config_path, an.cfg_hash[:12], "categories", len(an.cats), "models", len(an.models))
    rec = an.analyze(TEXT, label="smoke")
    schema = json.loads((ROOT / "schemas/review_record.schema.json").read_text())
    allowed = set(schema["$defs"]["finding"]["properties"]["clause_type"]["enum"])
    assert {f["clause_type"] for f in rec["findings"]} <= allowed, "clause id outside the schema enum"
    assert len(rec["findings"]) == len(an.cats) and set(CLAUSE_IDS) >= set(an.cats)
    validate_record(rec, TEXT)                       # offsets: text[start:end] == span text
    assert rec["metadata"]["contract_text_stored"] is False
    for f in rec["findings"]:
        print(f"  {f['clause_type']:30s} {f['status']:9s} conf {f['confidence']}")
    gl = next(f for f in rec["findings"] if f["clause_type"] == "governing_law")
    assert gl["status"] == "present" and "New York" in gl["evidence_spans"][0]["text"], "governing law not found"
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
