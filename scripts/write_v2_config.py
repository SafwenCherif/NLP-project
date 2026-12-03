"""Gate 8: write configs/final_config_v2.json (3-seed ensemble) from reports/gate8_results.json.
Validation-derived settings only. The v1 config and its test result are left untouched."""
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "reports/gate8_results.json").read_text())
v1 = json.loads((ROOT / "configs/final_config.json").read_text())
V0 = v1["categories"]
def sha(p):
    h = hashlib.sha256()
    with open(ROOT / p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
cks = [f"checkpoints/base_seed{s}_e3/epoch3.pt" for s in (42, 43, 44)]
F = R["tuning"]["Full"]
runs = {s: json.loads((ROOT / f"checkpoints/base_seed{s}_e3/train_run.json").read_text()) for s in (42, 43, 44)}
cfg = {
    "status": "v2 FROZEN on validation (post-hoc hardening after the first test run)",
    "supersedes": {"config": "configs/final_config.json", "config_sha256": v1["config_sha256"]},
    "system": v1["system"] + " (logit-averaging ensemble of 3 seeds)",
    "categories": V0,
    "reader": {"hub_id": v1["reader"]["hub_id"], "revision": v1["reader"]["revision"],
               "checkpoints": [{"path": p, "sha256": sha(p), "seed": s} for p, s in zip(cks, (42, 43, 44))],
               "ensemble": "average of start and end logits over the checkpoints",
               "freeze_word_embeddings": True, "max_seq_len": 384, "precision": v1["reader"]["precision"]},
    "training": {**v1["training"], "seeds": [42, 43, 44]},
    "training_gpu": {"name": runs[42]["gpu"], "peak_allocated_mib_per_run": max(r["peak_allocated_mib"] for r in runs.values()),
                     "seconds_per_run": [runs[s]["total_seconds"] for s in (42, 43, 44)]},
    "chunking": v1["chunking"], "chunk_overlap": v1["chunk_overlap"],
    "retrieval": {**v1["retrieval"], "k_per_category": F["k"]},
    "decoding": {**v1["decoding"], "tau_present_per_category": {c: F["params"][c]["tau"] for c in V0},
                 "tau_span_per_category": {c: F["params"][c]["tau_span"] for c in V0},
                 "spans_per_chunk_per_category": {c: F["params"][c]["n_per_chunk"] for c in V0}},
    "uncertain_band": {**v1["uncertain_band"], "half_width_logits": R["chosen_band"]},
    "calibration_file": "configs/calibration_v2.json",
    "split_file_sha256": v1["split_file_sha256"],
    "tuned_on": "validation only (81 contracts)",
    "validation_cv5_estimate_of_the_tuning_procedure": R["cv5_estimate"]["Full_bm25_topk_reader"],
}
cfg["config_sha256"] = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
(ROOT / "configs/final_config_v2.json").write_text(json.dumps(cfg, indent=2))
print(cfg["config_sha256"])
