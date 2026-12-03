import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contractlens.export.records import apply_review, to_csv, validate_record

TEXT = "Intro. This Agreement is governed by the laws of Delaware. End."
S = "This Agreement is governed by the laws of Delaware."
A = TEXT.index(S)


def rec(status="present", spans=None):
    spans = [{"text": S, "start_char": A, "end_char": A + len(S)}] if spans is None else spans
    return {"contract_title": "x", "findings": [{"clause_type": "governing_law", "status": status,
            "evidence_spans": spans, "confidence": 0.9, "review_required": False}]}


def test_valid_record_passes():
    validate_record(rec(), TEXT)


@pytest.mark.parametrize("bad", [
    rec(spans=[{"text": "wrong", "start_char": A, "end_char": A + 5}]),   # not a slice
    rec(spans=[{"text": S, "start_char": A, "end_char": A + len(S) + 999}]),  # out of range
    rec(status="absent"),                                                    # absent with a span
    rec(status="present", spans=[]),                                          # present without span
    rec(status="maybe"),
])
def test_invalid_records_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_record(bad, TEXT)


def test_review_accept_and_correct_and_csv():
    r = rec()
    ok = apply_review(r, {"governing_law": {"final_status": "present", "spans": r["findings"][0]["evidence_spans"]}}, TEXT)
    assert ok["findings"][0]["reviewer_decision"] == "accepted"
    cor = apply_review(r, {"governing_law": {"final_status": "uncertain", "spans": r["findings"][0]["evidence_spans"]}}, TEXT)
    f = cor["findings"][0]
    assert f["reviewer_decision"] == "corrected" and f["model_status"] == "present" and f["status"] == "uncertain"
    assert apply_review(r, {}, TEXT)["findings"][0]["reviewer_decision"] == "unreviewed"
    assert "governing_law,,present" in to_csv(ok).replace("\r", "")
    assert "contract_text" not in str(ok)


def test_review_with_bad_span_is_refused_not_repaired():
    r = rec()
    with pytest.raises(ValueError):
        apply_review(r, {"governing_law": {"final_status": "present",
                     "spans": [{"text": "Delaware", "start_char": 0, "end_char": 8}]}}, TEXT)


def test_reject_is_recorded_and_schema_file_matches_validator():
    import json
    r = rec()
    out = apply_review(r, {"governing_law": {"final_status": "absent", "spans": []}}, TEXT)
    assert out["findings"][0]["reviewer_decision"] == "rejected"
    # reviewer adds a span to an absent finding: corrected, not rejected
    a = rec(status="absent", spans=[])
    out2 = apply_review(a, {"governing_law": {"final_status": "present", "spans": r["findings"][0]["evidence_spans"]}}, TEXT)
    assert out2["findings"][0]["reviewer_decision"] == "corrected"
    schema = json.loads((Path(__file__).resolve().parents[1] / "schemas/review_record.schema.json").read_text())
    assert set(schema["required"]) == {"contract_title", "findings"}
    f = schema["$defs"]["finding"]
    assert set(f["required"]) == {"clause_type", "status", "evidence_spans", "confidence", "review_required"}
    assert set(f["properties"]["reviewer_decision"]["enum"]) == {"accepted", "corrected", "rejected", "unreviewed"}
    assert set(f["properties"]["clause_type"]["enum"]) == {"governing_law", "expiration_date", "anti_assignment"}
    # a valid record has every key the schema requires
    for key in f["required"]:
        assert key in r["findings"][0]
