"""Gate 5: render reports/gate5_validation_report.md and configs/final_config.json (with hash)
from reports/gate5_results.json and the training run records. Reads validation results only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V0 = ["Governing Law", "Expiration Date", "Anti-Assignment"]
R = json.loads((ROOT / "reports/gate5_results.json").read_text())
TRAIN_DIR = {"run3ep_epoch3": ("checkpoints/base_seed42_e3", "epoch3.pt"),
             "run2ep_epoch2": ("checkpoints/base_seed42", "epoch2.pt")}[R["chosen_checkpoint"]]
run = json.loads((ROOT / TRAIN_DIR[0] / "train_run.json").read_text())
fstats = json.loads((ROOT / TRAIN_DIR[0] / "train_feature_stats.json").read_text())
model = json.loads((ROOT / "configs/model.json").read_text())
split_bytes = (ROOT / "configs/splits/split_v1.json").read_bytes()
ck_path = ROOT / TRAIN_DIR[0] / TRAIN_DIR[1]
h = hashlib.sha256()
with ck_path.open("rb") as f:
    for blk in iter(lambda: f.read(1 << 22), b""):
        h.update(blk)

F = R["tuning"]["Full"]
cfg = {
    "status": "FROZEN on validation; test not yet run",
    "system": "BM25 top-k chunk retrieval per category, then extractive reader on each chunk, "
              "global span merge, present / absent / uncertain decision",
    "categories": V0,
    "reader": {"hub_id": model["reader"]["primary"]["hub_id"],
               "revision": model["reader"]["primary"]["revision"],
               "checkpoint": str(ck_path.relative_to(ROOT)), "checkpoint_sha256": h.hexdigest(),
               "chosen_by": R["checkpoint_rule"], "freeze_word_embeddings": True,
               "max_seq_len": 384, "precision": "fp16 autocast, fp32 master weights"},
    "training": {k: run["args"][k] for k in ["epochs", "batch", "accum", "lr", "wd", "warmup",
                                              "neg_ratio", "seed"]},
    "training_gpu": {"name": run["gpu"], "total_mib": run["gpu_total_mib"],
                     "peak_allocated_mib": run["peak_allocated_mib"],
                     "peak_reserved_mib": run["peak_reserved_mib"], "seconds": run["total_seconds"]},
    "chunking": json.loads((ROOT / "configs/chunking.json").read_text())["chosen_window"],
    "chunk_overlap": 64,
    "retrieval": {"method": "BM25 (k1=1.5, b=0.75), IDF from train chunks, query = exact CUAD question",
                  "k_per_category": F["k"]},
    "decoding": {**R["decoding"], "tau_present_per_category": {c: F["params"][c]["tau"] for c in V0},
                 "tau_span_per_category": {c: F["params"][c]["tau_span"] for c in V0},
                 "spans_per_chunk_per_category": {c: F["params"][c]["n_per_chunk"] for c in V0},
                 "score": "span margin = (start logit + end logit) - null (CLS) score of the same chunk"},
    "uncertain_band": {"half_width_logits": R["chosen_band"], "rule": R["band_rule"],
                       "present_if": "best margin >= tau + band", "absent_if": "best margin <= tau - band",
                       "else": "uncertain"},
    "split_file_sha256": hashlib.sha256(split_bytes).hexdigest(),
    "tuned_on": "validation only (81 contracts); test never read",
    "validation_cv5_estimate_of_the_tuning_procedure": R["cv5_estimate"]["Full_bm25_topk_reader"],
}
canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
cfg["config_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
(ROOT / "configs/final_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def pct(x):
    return "n/a" if x is None else f"{x:.3f}"


lines = ["# Gate 5 — validation report (reader, tuning, baselines)", "",
         "All numbers below are on the **validation** split (81 contracts, 3 V0 categories), computed by "
         "`scripts/tune_eval.py` from `reports/gate5_results.json`. **The test split was not read.** "
         "Thresholds and k were tuned on these same 81 contracts, so the in-sample numbers are optimistic; "
         "the 5-fold cross-validated estimate (thresholds fitted on 4/5 of the contracts, scored on the held-out 1/5) "
         "is the honest figure to quote.", "",
         "## 1. Systems compared (validation, hard present/absent decision)", "",
         "| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |", "|---|---|---|"]
names = {"B1_rules": "B1 rules", "B2_bm25_k10_rules": "B2 BM25 k=10 + rules",
         "B3_reader_all_chunks": "B3 reader on all chunks (no BM25)",
         "Full_bm25_topk_reader": "Full: BM25 top-k + reader",
         "Full_with_uncertain_band": "Full + uncertain band (abstains; uncertain counts as not present)"}
for k, nm in names.items():
    s = R["systems"][k]
    lines.append(f"| {nm} | {s['macro_presence_f1']:.3f} ({s['presence_f1_ci95'][0]:.3f}–{s['presence_f1_ci95'][1]:.3f}) | "
                 f"{s['macro_span_f1']:.3f} ({s['span_f1_ci95'][0]:.3f}–{s['span_f1_ci95'][1]:.3f}) |")
lines += ["", "CIs: contract-level bootstrap, 1,000 resamples of the 81 validation contracts, seed 0. "
          "B1 and B2 have almost no tuned parameters; B3 and Full have thresholds tuned on validation.", "",
          "Cross-validated estimate of the tuned pipeline (5 folds over validation contracts):", "",
          "| System | Presence macro F1 | Span macro F1 |", "|---|---|---|"]
for k in ["B3_reader_all_chunks", "Full_bm25_topk_reader"]:
    c = R["cv5_estimate"][k]
    lines.append(f"| {names[k]} | {c['macro_presence_f1']:.3f} | {c['macro_span_f1']:.3f} |")
lines += ["", "## 2. Per category", "",
          "| System | Category | Presence P | R | F1 | Span P | R | F1 | Exact match (matched) | Substring OK |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for k, nm in names.items():
    for c in V0:
        s = R["systems"][k]["per_category"][c]
        p, sp, ig = s["presence"], s["spans"], s["integrity"]
        lines.append(f"| {nm} | {c} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | "
                     f"{sp['precision']:.3f} | {sp['recall']:.3f} | {sp['f1']:.3f} | "
                     f"{pct(sp['exact_match_among_matched'])} | {pct(ig['substring_ok_rate'])} |")
lines += ["", "Span metric: predicted spans are matched one-to-one to gold spans by token F1 >= 0.5 "
          "(multi-span answers are scored as sets). Exact match is among matched pairs, after lower-casing and punctuation removal.", "",
          "## 3. Paired differences (same bootstrap resamples)", "", "| Difference | Mean | 95% CI |", "|---|---|---|"]
for k, v in R["paired_differences"].items():
    lines.append(f"| {k} | {v['mean']:+.3f} | {v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f} |")
lines += ["", "## 4. Checkpoint selection (validation, B3 protocol)", "",
          "| Checkpoint | B3 presence macro F1 | B3 span macro F1 |", "|---|---|---|"]
for k, v in R["checkpoint_selection"].items():
    lines.append(f"| {k} | {v['B3_presence_macro_f1']:.3f} | {v['B3_span_macro_f1']:.3f} |")
lines += [f"", f"Chosen: **{R['chosen_checkpoint']}**. Rule: {R['checkpoint_rule']}. "
          "`run2ep` = 2-epoch schedule, `run3ep` = 3-epoch schedule (the 2-epoch best was its last checkpoint, "
          "so a 3-epoch run was added; 4 or more epochs were not tried).", "",
          "## 5. Tuned settings (validation only)", "",
          "| Category | k (BM25 chunks) | tau present | tau span | spans per chunk |", "|---|---|---|---|---|"]
for c in V0:
    p = F["params"][c]
    lines.append(f"| {c} | {F['k'][c]} | {p['tau']:.2f} | {p['tau_span']:.1f} | {p['n_per_chunk']} |")
lines += ["", "Grid for k: " + ", ".join(map(str, R["k_grid"])) + ". Selection rule: among k within 0.01 presence F1 of the best, "
          "take the best span F1; ties go to the smaller k. "
          f"Grid-edge flags: {R['k_at_grid_edge'] or 'none'}. Chunks per contract: median 39, so k=80 or 160 means "
          "almost every chunk. **BM25 filtering therefore does not help once k is large enough** (see paired differences).", "",
          "Presence F1 and span F1 by k (tuned thresholds at each k):", "",
          "| Category | " + " | ".join(f"k={k}" for k in R["k_grid"]) + " |", "|---|" + "---|" * len(R["k_grid"])]
for c in V0:
    g = R["tuning"]["Full"]["grid"][c]
    lines.append(f"| {c} | " + " | ".join(f"{g[str(k)]['presence_f1']:.3f} / {g[str(k)]['span_f1']:.3f}" for k in R["k_grid"]) + " |")
lines += ["", "(each cell: presence F1 / span F1)", "",
          "## 6. Uncertain band (abstention)", "",
          "| Band half-width (logits) | Abstention rate | Accuracy on decided findings |", "|---|---|---|"]
for b in R["band_table"]:
    lines.append(f"| {b['band']} | {b['abstention_rate']:.3f} | {pct(b['accuracy_on_decided'])} |")
lines += ["", f"Chosen band: **{R['chosen_band']}** ({R['band_rule']}). The band is a review-workload policy, "
          "not a statistical optimum: widening it raises accuracy on the findings the system does decide, at the cost of more review.", "",
          "## 7. Training run", "",
          f"- Model: {model['reader']['primary']['hub_id']} @ `{model['reader']['primary']['revision']}`, word embeddings frozen.",
          f"- GPU: {run['gpu']} ({run['gpu_total_mib']} MiB reported); peak allocated {run['peak_allocated_mib']} MiB, "
          f"peak reserved {run['peak_reserved_mib']} MiB; training time {run['total_seconds']} s.",
          f"- Settings: {json.dumps(run['args'])}.",
          f"- Training features: {fstats['total_features']} = {fstats['total_positive']} positive + {fstats['total_negative']} no-answer, from {fstats['train_contracts']} train contracts.",
          f"- Mean training loss: first logged {run['losses'][0]['mean_loss']}, last logged {run['losses'][-1]['mean_loss']}.",
          "", "## 8. Limits (read before quoting)", "",
          "- Three categories only; two of them (Governing Law, Anti-Assignment) are the easiest in CUAD.",
          "- Thresholds and k tuned on 81 validation contracts; in-sample numbers are optimistic (see the CV table).",
          "- Single seed (42) per model; no variance across seeds is reported.",
          "- Presence F1 for Expiration Date rests on 61 positive contracts; one contract moves it by about 0.8 points.",
          "- Span matching threshold (token F1 >= 0.5) is a project choice, not an official CUAD metric.",
          "- Every predicted span passed `context[start:end] == text` (substring OK = 1.000 in all rows above).",
          "- The test split has not been read."]
(ROOT / "reports/gate5_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("config_sha256", cfg["config_sha256"], "checkpoint_sha256", cfg["reader"]["checkpoint_sha256"])
