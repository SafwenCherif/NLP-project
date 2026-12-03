"""End-to-end test of the app pipeline on a short invented contract (CPU; skipped if the checkpoint is absent)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.export.records import CLAUSE_IDS  # noqa: E402

CFG = ROOT / "configs/final_config.json"
pytestmark = pytest.mark.skipif(not CFG.exists() or not (ROOT / "checkpoints").exists(), reason="no checkpoint")

TEXT = ("SERVICES AGREEMENT\n\nThis Agreement is entered into as of January 1, 2024 between Alpha Corp and Beta LLC.\n\n"
        "1. Term. This Agreement shall commence on the Effective Date and shall continue for a period of three (3) years, "
        "unless earlier terminated.\n\n2. Assignment. Neither party may assign this Agreement without the prior written "
        "consent of the other party.\n\n3. Governing Law. This Agreement shall be governed by and construed in accordance "
        "with the laws of the State of New York.\n")


@pytest.fixture(scope="module")
def analyzer():
    from contractlens.app.pipeline import Analyzer
    return Analyzer(device="cpu")


def test_findings_are_valid_and_exact(analyzer):
    rec = analyzer.analyze(TEXT, label="t")
    assert [f["clause_type"] for f in rec["findings"]] == [CLAUSE_IDS[c] for c in analyzer.cats]
    assert len(analyzer.cats) >= 3 and analyzer.cats[:3] == ["Governing Law", "Expiration Date", "Anti-Assignment"]
    for f in rec["findings"]:
        for s in f["evidence_spans"]:
            assert TEXT[s["start_char"]:s["end_char"]] == s["text"]
    assert rec["metadata"]["contract_text_stored"] is False
    assert rec["contract_title"] == "t" and rec["findings"][0]["clause_label"] == "Governing Law"
    gl = rec["findings"][0]
    assert gl["status"] == "present" and "New York" in gl["evidence_spans"][0]["text"]


def test_crlf_and_single_category(analyzer):
    t = TEXT.replace("\n", "\r\n")
    rec = analyzer.analyze(t, ["anti_assignment"])
    assert len(rec["findings"]) == 1
    for s in rec["findings"][0]["evidence_spans"]:
        assert t[s["start_char"]:s["end_char"]] == s["text"]


def test_bad_inputs_are_refused(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze("   ")
    with pytest.raises(ValueError):
        analyzer.analyze(TEXT, ["Not A Category"])
    with pytest.raises(ValueError):
        analyzer.analyze("x" * 2_000_001)


def test_non_english_gets_a_warning(analyzer):
    rec = analyzer.analyze("Le présent contrat est régi par le droit français. " * 30)
    assert rec["warnings"]


def test_v3_config_has_eight_categories_and_valid_hashes():
    import hashlib, json
    p = ROOT / "configs/final_config_v3.json"
    raw = json.loads(p.read_text())
    claimed = raw.pop("config_sha256")
    assert hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == claimed
    assert len(raw["categories"]) == 8 and set(raw["categories"]) <= set(CLAUSE_IDS)
    for c in raw["categories"]:
        assert c in raw["retrieval"]["k_per_category"] and c in raw["decoding"]["tau_present_per_category"]


def test_new_clause_types_detected(analyzer):
    text = ("MASTER AGREEMENT\n\n1. Liability. In no event shall either party's aggregate liability under this Agreement exceed the fees paid "
            "in the twelve months preceding the claim.\n\n2. Audit. Customer may, upon reasonable notice, audit the books and records of "
            "Supplier relating to the fees charged.\n\n3. Termination. Either party may terminate this Agreement for convenience upon "
            "thirty (30) days prior written notice.\n")
    rec = analyzer.analyze(text, ["cap_on_liability", "audit_rights", "termination_for_convenience"])
    got = {f["clause_type"]: f for f in rec["findings"]}
    assert got["cap_on_liability"]["status"] == "present" and "exceed" in got["cap_on_liability"]["evidence_spans"][0]["text"]
    for f in rec["findings"]:
        for s in f["evidence_spans"]:
            assert text[s["start_char"]:s["end_char"]] == s["text"]
