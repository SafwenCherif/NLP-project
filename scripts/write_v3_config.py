"""Part A1: write configs/final_config_v3.json (8 categories, 3-seed joint ensemble) from the validation
results reports/gate_v3_results.json. Validation-derived settings only; v1 and v2 configs stay untouched.

  .venv/bin/python -I scripts/write_v3_config.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "reports/gate_v3_results.json").read_text())
v2 = json.loads((ROOT / "configs/final_config_v2.json").read_text())
reg = json.loads((ROOT / "configs/hub_registry.json").read_text())
CATS = ["Governing Law", "Expiration Date", "Anti-Assignment", "Cap On Liability",
        "Termination For Convenience", "Renewal Term", "Audit Rights", "License Grant"]
SEEDS = (42, 43, 44)


def sha(p):
    h = hashlib.sha256()
    with open(ROOT / p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


hub = {f["local"]: f for f in reg["files"] if "final_config_v3" in f["used_by"]}
cks = [f"checkpoints/v3_seed{s}/epoch3.pt" for s in SEEDS]
runs = {s: json.loads((ROOT / f"checkpoints/v3_seed{s}/train_run.json").read_text()) for s in SEEDS}
F = R["tuning"]["Full"]
cfg = {
    "status": "v3 FROZEN on validation (8 categories); the test split was not read before this file was written",
    "extends": {"config": "configs/final_config_v2.json", "config_sha256": v2["config_sha256"],
                "note": "v1/v2 test results for the first three categories stay valid and are not re-run"},
    "system": v2["system"],
    "categories": CATS,
    "reader": {"hub_id": v2["reader"]["hub_id"], "revision": v2["reader"]["revision"],
               "checkpoints": [{"path": p, "sha256": sha(p), "seed": s,
                                "huggingface": {"repo_id": reg["repo_id"], "file": hub[p]["remote"],
                                                "revision": hub[p]["revision"]}}
                               for p, s in zip(cks, SEEDS)],
               "ensemble": "average of start and end logits over the checkpoints",
               "freeze_word_embeddings": True, "max_seq_len": 384, "precision": v2["reader"]["precision"],
               "joint_training_categories": CATS},
    "training": {**v2["training"], "seeds": list(SEEDS)},
    "training_gpu": {"name": runs[42]["gpu"], "peak_allocated_mib_per_run": max(r["peak_allocated_mib"] for r in runs.values()),
                     "seconds_per_run": [runs[s]["total_seconds"] for s in SEEDS]},
    "chunking": v2["chunking"], "chunk_overlap": v2["chunk_overlap"],
    "retrieval": {**v2["retrieval"], "k_per_category": F["k"]},
    "decoding": {**v2["decoding"], "tau_present_per_category": {c: F["params"][c]["tau"] for c in CATS},
                 "tau_span_per_category": {c: F["params"][c]["tau_span"] for c in CATS},
                 "spans_per_chunk_per_category": {c: F["params"][c]["n_per_chunk"] for c in CATS}},
    "uncertain_band": {**v2["uncertain_band"], "half_width_logits": R["chosen_band"]},
    "calibration_file": "configs/calibration_v3.json",
    "split_file_sha256": v2["split_file_sha256"],
    "tuned_on": "validation only (81 contracts)",
    "validation_cv5_estimate_of_the_tuning_procedure": R["cv5_estimate"]["Full_bm25_topk_reader"],
}
cfg["config_sha256"] = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
(ROOT / "configs/final_config_v3.json").write_text(json.dumps(cfg, indent=2))
print(cfg["config_sha256"])
