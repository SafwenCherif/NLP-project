"""Gate 5: run the trained reader on EVERY chunk of a split for the V0 categories and cache
the n-best candidate spans (global character offsets) and the null score per chunk.
Everything downstream (B3 = all chunks, BM25 top-k, thresholds) is computed from this cache.

  .venv/bin/python -I scripts/infer_reader.py --ckpt checkpoints/base_seed42/epoch1.pt --split val --out data/processed/cands_val_epoch1.jsonl
The split 'test' is refused unless --final-test is passed (only the final frozen run does that).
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
from transformers import AutoModelForQuestionAnswering, AutoTokenizer  # noqa: E402

from contractlens.io.loaders import CATSETS, load_questions, load_split  # noqa: E402
from contractlens.qa.decode import nbest_spans  # noqa: E402
from contractlens.qa.features import encode_pair  # noqa: E402

CFG = json.loads((ROOT / "configs/model.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=["base", "small"], default="base")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-best", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--cats", choices=sorted(CATSETS), default="v0")
    ap.add_argument("--final-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.final_test:
        raise SystemExit("refusing to read the test split without --final-test")

    spec = CFG["reader"]["primary" if args.model == "base" else "fallback"]
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(spec["hub_id"], revision=spec["revision"])
    models = []
    for ck in args.ckpt.split(","):  # several checkpoints = logit-averaging ensemble
        m = AutoModelForQuestionAnswering.from_pretrained(spec["hub_id"], revision=spec["revision"],
                                                          dtype=torch.float32)
        m.load_state_dict(torch.load(ROOT / ck, map_location="cpu"))
        models.append(m.to(dev).eval())

    titles, contexts, chunks, _ = load_split(args.split, allow_test=args.final_test)
    questions = load_questions()
    items = []  # (title, cat, chunk_idx, chunk_start, chunk_text, enc, ctx_offsets)
    for t in titles:
        ctx = contexts[t]
        for c in chunks[t]:
            text = ctx[c["char_start"]:c["char_end"]]
            for cat in CATSETS[args.cats]:
                enc, offs = encode_pair(tok, questions[cat], text, 384)
                items.append((t, cat, c["chunk_index"], c["char_start"], text, enc["input_ids"], offs))
    order = sorted(range(len(items)), key=lambda i: len(items[i][5]))
    print("sequences", len(items), flush=True)
    results = {}
    t0 = time.time()
    with torch.no_grad():
        for bi in range(0, len(order), args.batch):
            idx = order[bi:bi + args.batch]
            n = max(len(items[i][5]) for i in idx)
            ids = torch.full((len(idx), n), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                L = len(items[i][5])
                ids[r, :L] = torch.tensor(items[i][5])
                mask[r, :L] = 1
            sl = el = 0
            with torch.autocast("cuda", dtype=torch.float16):
                for model in models:
                    o = model(input_ids=ids.to(dev), attention_mask=mask.to(dev))
                    sl = sl + o.start_logits.float() / len(models)
                    el = el + o.end_logits.float() / len(models)
            sl, el = sl.cpu().numpy(), el.cpu().numpy()
            for r, i in enumerate(idx):
                t, cat, ci, cs, text, inp, offs = items[i]
                L = len(inp)
                null, spans = nbest_spans(sl[r, :L], el[r, :L], offs, text, args.n_best, args.max_tokens)
                results[(t, cat, ci)] = {"contract_title": t, "category": cat, "chunk_index": ci,
                                         "null": null,
                                         "spans": [[cs + a, cs + b, sc] for a, b, sc in spans]}
            if (bi // args.batch) % 100 == 0:
                print(f"{bi}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    outp = ROOT / args.out
    with outp.open("w", encoding="utf-8") as f:
        for k in sorted(results):
            f.write(json.dumps(results[k]) + "\n")
    print("wrote", outp, len(results), f"{time.time() - t0:.0f}s",
          "peak_mib", round(torch.cuda.max_memory_allocated() / 2**20))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
