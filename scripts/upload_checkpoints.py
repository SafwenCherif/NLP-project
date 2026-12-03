"""Upload the v3 checkpoints to the private Hugging Face model repository (new folder categories-v3/).
Uses the login already saved on this machine (the token is never read or printed here). Validation results
must exist first; nothing derived from the test split is uploaded.
  .venv/bin/python -I scripts/upload_checkpoints.py
"""
import json
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
reg = json.loads((ROOT / "configs/hub_registry.json").read_text())
assert (ROOT / "reports/gate_v3_results.json").exists(), "validation results must exist before uploading"
api = HfApi()
ops = [CommitOperationAdd(path_in_repo=f"categories-v3/seed{s}/epoch3.pt",
                          path_or_fileobj=str(ROOT / f"checkpoints/v3_seed{s}/epoch3.pt")) for s in (42, 43, 44)]
ops.append(CommitOperationAdd(path_in_repo="categories-v3/reports/gate_v3_results.json",
                              path_or_fileobj=str(ROOT / "reports/gate_v3_results.json")))
info = api.create_commit(reg["repo_id"], ops, commit_message="Add v3 8-category joint reader checkpoints (3 seeds) and validation results")
print("commit", info.oid)
print(json.dumps({"commit": info.oid}))
