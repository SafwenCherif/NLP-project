"""End-to-end test of the app pipeline on a short invented contract (CPU; skipped if the checkpoint is absent)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
    assert [f["clause_type"] for f in rec["findings"]] == ["governing_law", "expiration_date", "anti_assignment"]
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
