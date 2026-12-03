"""Gate 5: train the extractive reader on TRAIN contracts only (V0 categories).

  .venv/bin/python -I scripts/train_reader.py --out checkpoints/base_seed42
Validation and test labels are never read here. Checkpoints go to checkpoints/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForQuestionAnswering, AutoTokenizer  # noqa: E402

from contractlens.io.loaders import CATSETS, load_questions, load_split  # noqa: E402
from contractlens.qa.sampling import build_train_examples  # noqa: E402
from contractlens.retrieve.bm25 import BM25, tokenize  # noqa: E402

CFG = json.loads((ROOT / "configs/model.json").read_text())


def pad(feats, pad_id, dev):
    n = max(len(f.input_ids) for f in feats)
    ids = torch.full((len(feats), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(feats), n), dtype=torch.long)
    for b, f in enumerate(feats):
        ids[b, :len(f.input_ids)] = torch.tensor(f.input_ids)
        mask[b, :len(f.input_ids)] = 1
    sp = torch.tensor([f.start for f in feats])
    ep = torch.tensor([f.end for f in feats])
    return ids.to(dev), mask.to(dev), sp.to(dev), ep.to(dev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/base_seed42")
    ap.add_argument("--cats", choices=sorted(CATSETS), default="v0")
    ap.add_argument("--model", choices=["base", "small"], default="base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--neg-ratio", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="debug only")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    spec = CFG["reader"]["primary" if args.model == "base" else "fallback"]
    hub, rev = spec["hub_id"], spec["revision"]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_properties(0)

    tok = AutoTokenizer.from_pretrained(hub, revision=rev)
    titles, contexts, chunks, gold = load_split("train")
    questions = load_questions()
    docs = [tokenize(contexts[t][c["char_start"]:c["char_end"]]) for t in titles for c in chunks[t]]
    bm25 = BM25(docs)
    ctoks = {t: [tokenize(contexts[t][c["char_start"]:c["char_end"]]) for c in chunks[t]] for t in titles}
    cache = {}

    def rank(t, cat):
        if (t, cat) not in cache:
            cache[(t, cat)] = bm25.rank(tokenize(questions[cat]), ctoks[t], len(ctoks[t]))
        return cache[(t, cat)]

    feats, stats = build_train_examples(tok, contexts, chunks, gold, questions, CATSETS[args.cats], rank,
                                        max_len=384, neg_ratio=args.neg_ratio, seed=args.seed)
    stats["train_contracts"] = len(titles)
    (out / "train_feature_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "per_category"}), flush=True)

    model = AutoModelForQuestionAnswering.from_pretrained(hub, revision=rev, dtype=torch.float32).to(dev)
    model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    decay = [p for n, p in named if p.ndim > 1]
    no_decay = [p for n, p in named if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    trainable = [p for _, p in named]
    scaler = torch.amp.GradScaler("cuda")

    per_epoch_micro = math.ceil(len(feats) / args.batch)
    steps_per_epoch = math.ceil(per_epoch_micro / args.accum)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup * total_steps))

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        return args.lr * max(0.0, (total_steps - step) / max(1, total_steps - warm))

    run = {"hub_id": hub, "revision": rev, "gpu": gpu.name, "gpu_total_mib": round(gpu.total_memory / 2**20),
           "args": vars(args), "n_features": len(feats), "steps_per_epoch": steps_per_epoch,
           "total_optimizer_steps": total_steps, "torch": torch.__version__,
           "freeze_word_embeddings": True, "categories": CATSETS[args.cats], "losses": [], "epochs": []}
    rng = random.Random(args.seed)
    model.train()
    step = 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        order = list(range(len(feats)))
        rng.shuffle(order)
        batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        run_loss, run_n = 0.0, 0
        for bi, b in enumerate(batches):
            ids, mask, sp, epn = pad([feats[i] for i in b], tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=mask, start_positions=sp,
                             end_positions=epn).loss
            if not torch.isfinite(loss):
                print("non-finite loss, skipping batch", bi, flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / args.accum).backward()
            run_loss += float(loss.detach())
            run_n += 1
            if (bi + 1) % args.accum == 0 or bi == len(batches) - 1:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    avg = run_loss / max(1, run_n)
                    run["losses"].append({"epoch": ep, "step": step, "mean_loss": round(avg, 4),
                                          "lr": lr_at(step), "elapsed_s": round(time.time() - t0)})
                    print(f"epoch {ep} step {step}/{total_steps} loss {avg:.4f} "
                          f"elapsed {time.time() - t0:.0f}s", flush=True)
                    run_loss, run_n = 0.0, 0
                if args.max_steps and step >= args.max_steps:
                    break
        ck = out / f"epoch{ep}.pt"
        torch.save(model.state_dict(), ck)
        run["epochs"].append({"epoch": ep, "checkpoint": str(ck.relative_to(ROOT)), "steps_done": step,
                              "elapsed_s": round(time.time() - t0)})
        print("saved", ck, flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    run["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    run["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    run["total_seconds"] = round(time.time() - t0)
    (out / "train_run.json").write_text(json.dumps(run, indent=2))
    print("done", json.dumps({k: run[k] for k in ["peak_allocated_mib", "peak_reserved_mib", "total_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
