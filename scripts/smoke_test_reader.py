"""Gate 4: memory smoke test for the extractive reader on the 4 GB GPU.

One configuration per process, so peak-memory readings are not mixed.
Real TRAIN features (question + raw chunk, gold spans mapped to tokens), padded to
max_seq_len (worst case), a few AdamW steps under fp16 autocast. Records peak
allocated/reserved memory, losses, timings, and label-alignment statistics.
Test and validation labels are never read here.

Examples:
  .venv/bin/python -I scripts/smoke_test_reader.py --model small --batch 2 --freeze-embeddings 1
  .venv/bin/python -I scripts/smoke_test_reader.py --model base  --batch 2 --freeze-embeddings 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from transformers import AutoModelForQuestionAnswering, AutoTokenizer  # noqa: E402

from contractlens.preprocess.chunking import span_containment  # noqa: E402
from contractlens.qa.features import build_features  # noqa: E402

PROC = ROOT / "data/processed"
CONFIGS = ROOT / "configs"
REPORTS = ROOT / "reports"
MODELS = {"small": "microsoft/deberta-v3-small", "base": "microsoft/deberta-v3-base"}
V0 = ["Governing Law", "Expiration Date", "Anti-Assignment"]


def jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def resolve_revision(hub_id: str) -> str:
    cfg = json.loads((CONFIGS / "model.json").read_text())["tokenizer_and_reader"]
    if cfg["hub_id"] == hub_id:
        return cfg["revision"]
    return HfApi().model_info(hub_id).sha


def build_examples(tokenizer, max_seq_len: int, n_pos: int, n_neg: int):
    """Real TRAIN examples for V0 categories: positives (gold fully in chunk) and negatives."""
    split = json.loads((CONFIGS / "splits/split_v1.json").read_text())
    train = set(split["train_titles"])
    questions = json.loads((CONFIGS / "categories.json").read_text())["categories"]
    contexts = {r["contract_title"]: r["context"] for r in jsonl(PROC / "contexts.jsonl")
                if r["contract_title"] in train}
    chunks = {}
    for r in jsonl(PROC / "chunks.jsonl"):
        if r["contract_title"] in train:
            chunks.setdefault(r["contract_title"], []).append(r)
    gold = {}
    for r in jsonl(PROC / "canonical_train_val.jsonl"):
        if r["contract_title"] in train and r["category"] in V0:
            gold[(r["contract_title"], r["category"])] = r["answer_spans"]

    positives, negatives = [], []
    stats = {"positive_spans": 0, "aligned_exact": 0, "aligned_loose": 0, "misaligned": 0,
             "chunks_dropped_all_misaligned": 0, "gold_not_in_any_chunk": 0}
    for t in sorted(contexts):
        ctx = contexts[t]
        cs = sorted(chunks.get(t, []), key=lambda c: c["chunk_index"])
        starts = [c["char_start"] for c in cs]
        ends = [c["char_end"] for c in cs]
        for cat in V0:
            q = questions[cat]
            spans = gold.get((t, cat), [])
            # gold span -> chunk(s) that fully contain it
            per_chunk: dict[int, list[tuple[int, int, str]]] = {}
            for sp in spans:
                full_idx = [i for i in range(len(cs))
                            if starts[i] <= sp["start"] and sp["end"] <= ends[i]]
                if not full_idx:
                    stats["gold_not_in_any_chunk"] += 1
                    continue
                i = full_idx[0]
                per_chunk.setdefault(i, []).append(
                    (sp["start"] - starts[i], sp["end"] - starts[i], sp["text"]))
            for i, gl in per_chunk.items():
                chunk_txt = ctx[starts[i]:ends[i]]
                feats, st = build_features(tokenizer, q, chunk_txt, gl, max_len=max_seq_len)
                for k in ("positive_spans", "aligned_exact", "aligned_loose", "misaligned"):
                    stats[k] += st.get(k, 0)
                stats["chunks_dropped_all_misaligned"] += st.get("chunk_dropped_all_spans_misaligned", 0)
                positives.extend(f for f in feats if f.positive)
            # negatives: a chunk with no gold span for this category
            for i in range(len(cs)):
                if i in per_chunk:
                    continue
                feats, _ = build_features(tokenizer, q, ctx[starts[i]:ends[i]], [], max_len=max_seq_len)
                negatives.extend(feats)
                break  # one negative per (contract, category) is enough for the smoke test
    return positives[:n_pos], negatives[:n_neg], stats


def pad_batch(feats, max_seq_len: int, pad_id: int, device):
    ids = torch.full((len(feats), max_seq_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(feats), max_seq_len), dtype=torch.long)
    ttype = torch.zeros((len(feats), max_seq_len), dtype=torch.long)
    for b, f in enumerate(feats):
        n = len(f.input_ids)
        ids[b, :n] = torch.tensor(f.input_ids)
        mask[b, :n] = torch.tensor(f.attention_mask)
        if f.token_type_ids is not None:
            ttype[b, :n] = torch.tensor(f.token_type_ids)
    starts = torch.tensor([f.start for f in feats], dtype=torch.long)
    ends = torch.tensor([f.end for f in feats], dtype=torch.long)
    return (ids.to(device), mask.to(device), ttype.to(device), starts.to(device), ends.to(device))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=384)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--freeze-embeddings", type=int, default=1)
    ap.add_argument("--grad-ckpt", type=int, default=0)
    ap.add_argument("--fp16", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    hub = MODELS[args.model]
    rev = resolve_revision(hub)
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    name = f"{args.model}_b{args.batch}_seq{args.seq}_freeze{args.freeze_embeddings}_ckpt{args.grad_ckpt}_fp16{args.fp16}"
    out = {"config": name, "hub_id": hub, "revision": rev, "gpu": props.name,
           "gpu_total_mib": round(props.total_memory / 2**20), "batch": args.batch,
           "seq_len_padded": args.seq, "steps_requested": args.steps, "lr": args.lr,
           "freeze_word_embeddings": bool(args.freeze_embeddings),
           "gradient_checkpointing": bool(args.grad_ckpt), "fp16_autocast": bool(args.fp16),
           "seed": args.seed, "torch": torch.__version__,
           "transformers": __import__("transformers").__version__, "status": "not run"}

    tok = AutoTokenizer.from_pretrained(hub, revision=rev)
    # fp32 master weights; fp16 is applied by autocast only (GradScaler needs fp32 params)
    model = AutoModelForQuestionAnswering.from_pretrained(hub, revision=rev,
                                                          dtype=torch.float32).to(dev)
    out["loaded_param_dtype"] = str(next(model.parameters()).dtype)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.train()
    emb = model.base_model.embeddings.word_embeddings
    total_params = sum(p.numel() for p in model.parameters())
    if args.freeze_embeddings:
        emb.weight.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    out["params_total"] = total_params
    out["params_word_embeddings"] = emb.weight.numel()
    out["params_trainable"] = sum(p.numel() for p in trainable)
    out["weights_fp32_mib"] = round(total_params * 4 / 2**20)

    positives, negatives, align = build_examples(tok, args.seq, n_pos=args.steps * args.batch,
                                                 n_neg=args.steps * args.batch)
    out["alignment_on_train_V0_examples"] = align
    pool = []
    for i in range(args.steps * args.batch):
        if i % 2 == 0 and positives:
            pool.append(positives[(i // 2) % len(positives)])
        elif negatives:
            pool.append(negatives[(i // 2) % len(negatives)])
    out["examples_in_batches"] = {"positive": sum(f.positive for f in pool),
                                  "no_answer": sum(not f.positive for f in pool)}

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.fp16))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    losses, step_s = [], []
    try:
        for step in range(args.steps):
            feats = pool[step * args.batch:(step + 1) * args.batch]
            ids, mask, tt, sp, ep = pad_batch(feats, args.seq, tok.pad_token_id, dev)
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.fp16)):
                outputs = model(input_ids=ids, attention_mask=mask, token_type_ids=tt,
                                start_positions=sp, end_positions=ep)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_s.append(round(time.time() - t0, 3))
            losses.append(float(loss.detach().cpu()))
        out["status"] = "ok"
    except torch.cuda.OutOfMemoryError as exc:
        out["status"] = "OOM"
        out["error"] = str(exc).splitlines()[0][:200]
    torch.cuda.synchronize()
    out["losses"] = losses
    out["all_losses_finite"] = all(x == x and abs(x) < float("inf") for x in losses) if losses else None
    out["step_seconds"] = step_s
    out["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    out["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    out["headroom_vs_4096_mib"] = round(out["gpu_total_mib"] - out["peak_reserved_mib"])
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"smoke_test_{name}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["config", "status", "peak_allocated_mib",
                                         "peak_reserved_mib", "losses", "params_trainable"]},
                     indent=2))
    return 0 if out["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
