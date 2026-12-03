"""Output record schema, validation and export.

Record (spec names): {contract_title, findings: [{clause_type, status, evidence_spans:
[{text, start_char, end_char}], confidence, review_required}], metadata}.
`validate_record` raises ValueError listing every problem; it never repairs silently.
The contract text is NOT part of an exported record (only the evidence spans are).
"""

from __future__ import annotations

import csv
import io
import json

STATUSES = {"present", "absent", "uncertain"}
DECISIONS = {"accepted", "corrected", "rejected", "unreviewed"}
# spec schema: snake_case clause_type; the CUAD category name is kept as clause_label
CLAUSE_IDS = {"Governing Law": "governing_law", "Expiration Date": "expiration_date",
              "Anti-Assignment": "anti_assignment", "Cap On Liability": "cap_on_liability",
              "Termination For Convenience": "termination_for_convenience", "Renewal Term": "renewal_term",
              "Audit Rights": "audit_rights", "License Grant": "license_grant"}
CLAUSE_NAMES = {v: k for k, v in CLAUSE_IDS.items()}


def validate_record(rec: dict, text: str) -> None:
    errs: list[str] = []
    if not isinstance(rec.get("contract_title"), str) or not rec["contract_title"]:
        raise ValueError("contract_title must be a non-empty string")
    if not isinstance(rec.get("findings"), list):
        raise ValueError("findings must be a list")
    seen_types = set()
    for i, f in enumerate(rec["findings"]):
        p = f"findings[{i}]"
        for key in ("clause_type", "status", "evidence_spans", "confidence", "review_required"):
            if key not in f:
                errs.append(f"{p}: missing {key}")
        if errs and any(e.startswith(p) for e in errs):
            continue
        if f["status"] not in STATUSES:
            errs.append(f"{p}: bad status {f['status']!r}")
        if f["clause_type"] in seen_types:
            errs.append(f"{p}: duplicate clause_type {f['clause_type']!r}")
        seen_types.add(f["clause_type"])
        if not isinstance(f["confidence"], (int, float)) or not 0 <= f["confidence"] <= 1:
            errs.append(f"{p}: confidence must be in [0, 1]")
        if not isinstance(f["review_required"], bool):
            errs.append(f"{p}: review_required must be bool")
        if f["status"] == "present" and not f["evidence_spans"]:
            errs.append(f"{p}: present needs at least one span")
        if f["status"] == "absent" and f["evidence_spans"]:
            errs.append(f"{p}: absent must have no span")
        keys = set()
        for j, s in enumerate(f["evidence_spans"]):
            q = f"{p}.evidence_spans[{j}]"
            a, b = s.get("start_char"), s.get("end_char")
            if not (isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= len(text)):
                errs.append(f"{q}: bad offsets {a},{b}")
                continue
            if text[a:b] != s.get("text"):
                errs.append(f"{q}: text is not text[start_char:end_char]")
            if (a, b) in keys:
                errs.append(f"{q}: duplicate span")
            keys.add((a, b))
    if errs:
        raise ValueError("; ".join(errs))


def apply_review(rec: dict, review: dict, text: str) -> dict:
    """review: {clause_type: {"final_status": str, "spans": [{start_char,end_char,text}]}}.
    Returns a new record with reviewer decisions; validated against the text."""
    out = json.loads(json.dumps(rec))
    for f in out["findings"]:
        r = review.get(f["clause_type"])
        f["model_status"] = f["status"]
        f["model_spans"] = f["evidence_spans"]
        if r is None:
            f["reviewer_decision"] = "unreviewed"
            continue
        if r["final_status"] not in STATUSES:
            raise ValueError(f"bad final_status for {f['clause_type']}")
        spans = [{"text": s["text"], "start_char": s["start_char"], "end_char": s["end_char"]}
                 for s in r["spans"]]
        same = r["final_status"] == f["status"] and \
            [(s["start_char"], s["end_char"]) for s in spans] == \
            [(s["start_char"], s["end_char"]) for s in f["evidence_spans"]]
        if same:
            f["reviewer_decision"] = "accepted"
        elif f["model_status"] == "present" and r["final_status"] == "absent":
            f["reviewer_decision"] = "rejected"      # the reviewer rejects the model's finding
        else:
            f["reviewer_decision"] = "corrected"
        f["status"] = r["final_status"]
        f["evidence_spans"] = spans
        f["review_required"] = False
    validate_record(out, text)
    return out


def to_csv(rec: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["contract_title", "clause_type", "clause_label", "final_status", "model_status", "reviewer_decision",
                "confidence", "review_required", "span_index", "start_char", "end_char", "span_text"])
    for f in rec["findings"]:
        spans = f["evidence_spans"] or [None]
        for i, s in enumerate(spans):
            w.writerow([rec.get("contract_title", ""), f["clause_type"], f.get("clause_label", ""), f["status"],
                        f.get("model_status", f["status"]), f.get("reviewer_decision", "unreviewed"),
                        f["confidence"], f["review_required"], "" if s is None else i,
                        "" if s is None else s["start_char"], "" if s is None else s["end_char"],
                        "" if s is None else s["text"].replace("\n", " ")])
    return buf.getvalue()
