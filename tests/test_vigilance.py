import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contractlens.vigilance.points import parse_json_output, template_points, validate_points

CAP = ("In no event shall either party's aggregate liability exceed the fees paid in the twelve (12) months preceding the claim, "
       "except for breach of confidentiality. Neither party is liable for consequential damages.")
TFC = "Either party may terminate this Agreement for convenience upon thirty (30) days prior written notice to the other party."


def test_template_points_cite_exact_text():
    for ct, text in (("cap_on_liability", CAP), ("termination_for_convenience", TFC)):
        out = template_points(ct, [text])
        assert out["points"]
        ok, why = validate_points(out, [text], ct)
        assert len(ok) == len(out["points"]) and not why


def test_cap_features_found():
    ev = {p["evidence"] for p in template_points("cap_on_liability", [CAP])["points"]}
    assert any("except" in e for e in ev) and any("consequential" in e for e in ev)


def test_point_without_valid_quote_is_rejected():
    bad = {"points": [{"point": "x", "evidence": "text that is not in the clause", "hint": ""},
                      {"point": "ok", "evidence": "thirty (30) days", "hint": ""},
                      {"point": "This is illegal.", "evidence": "either party", "hint": ""}]}
    ok, why = validate_points(bad, [TFC], "termination_for_convenience")
    assert [p["evidence"] for p in ok] == ["thirty (30) days"] and len(why) == 2


def test_parse_json_output():
    assert parse_json_output('noise {"points": []} tail') == {"points": []}
    assert parse_json_output("no json here") is None
    assert parse_json_output("{broken") is None
