"""Vigilance service and the /api/vigilance route (template method; adapter test only if the adapter is present)."""
import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from contractlens.vigilance.service import VigilanceService  # noqa: E402

CAP = ("In no event shall either party's aggregate liability exceed the fees paid in the twelve (12) months preceding the claim, "
       "except for breach of confidentiality.")


def test_template_method_valid_and_quoted():
    r = VigilanceService().run("template", "cap_on_liability", [CAP])
    assert r["points"] and r["rejected"] == 0
    for p in r["points"]:
        assert p["evidence"] in CAP


def test_refusals():
    s = VigilanceService()
    with pytest.raises(ValueError):
        s.run("template", "governing_law", [CAP])
    with pytest.raises(ValueError):
        s.run("template", "cap_on_liability", ["   "])
    with pytest.raises(ValueError):
        s.run("magic", "cap_on_liability", [CAP])


@pytest.fixture(scope="module")
def server():
    spec = importlib.util.spec_from_file_location("run_app", ROOT / "scripts/run_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Stub:
        cats, cfg_hash = ["cap_on_liability"], "x" * 64
    mod.ANALYZER, mod.LOCK = Stub(), threading.Lock()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(base, payload):
    req = urllib.request.Request(base + "/api/vigilance", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_route(server):
    code, r = post(server, {"clause_type": "cap_on_liability", "method": "template", "spans": [CAP]})
    assert code == 200 and r["points"]
    assert post(server, {"clause_type": "governing_law", "method": "template", "spans": [CAP]})[0] == 400
    assert post(server, {"clause_type": "cap_on_liability", "method": "template", "spans": "x"})[0] == 400


@pytest.mark.skipif(not (ROOT / "checkpoints/vigilance_lora/adapter_model.safetensors").exists(), reason="no adapter")
def test_adapter_output_is_validated():
    r = VigilanceService().run("adapter", "termination_for_convenience",
                               ["Either party may terminate this Agreement for convenience upon thirty (30) days prior written notice."])
    assert r["method"] == "adapter"
    for p in r["points"]:
        assert p["evidence"] in "Either party may terminate this Agreement for convenience upon thirty (30) days prior written notice."
