"""Optional extension: generate vigilance points with approach (a) template, (b) zero/few-shot LLM, (c) LoRA LLM.

  .venv/bin/python -I scripts/vigilance_generate.py --mode template|zeroshot|fewshot|lora --split eval --out data/processed/vigilance/out_template.jsonl
Evaluation clauses are fixed by configs/vigilance.json (seeded). split `eval` reads TEST gold evidence spans of the two
clause types (allowed: the proposal asks for a blind evaluation on test clauses); split `train` reads TRAIN spans.
Every output is validated: valid JSON, exact quotes, short, no legal-claim wording. Rejected points are counted, not hidden.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contractlens.io.loaders import load_split  # noqa: E402
from contractlens.vigilance.points import parse_json_output, template_points, validate_points  # noqa: E402

CFG = json.loads((ROOT / "configs/vigilance.json").read_text())
SHOTS = json.loads((ROOT / "configs/vigilance_fewshot.json").read_text())
SYSTEM = ("You help a human reviewer read contract clauses. You never give legal advice and never say what the law requires. "
          "You only point at what the clause text says or leaves open. Answer with JSON only.")


def pick_clauses(split: str):
    """Fixed, seeded selection of gold evidence spans: [{id, clause_type, title, text}]."""
    titles, _, _, gold = load_split("test" if split == "eval" else "train", allow_test=(split == "eval"))
    n = CFG["eval_clauses_per_type"] if split == "eval" else CFG["train_cards_per_type"]
    rng = random.Random(CFG["split_seed"])
    out = []
    for ct, label in CFG["clause_types"].items():
        pool = sorted((t, g["text"]) for t in titles for g in gold.get((t, label), [])
                      if 15 <= len(g["text"].split()) <= CFG["max_clause_words"])
        rng.shuffle(pool)
        seen, k = set(), 0
        for t, text in pool:                      # one clause per contract
            if t in seen:
                continue
            seen.add(t)
            out.append({"id": f"{ct}-{k:02d}", "clause_type": ct, "title": t, "text": text})
            k += 1
            if k == n:
                break
    return out


def user_prompt(label: str, text: str) -> str:
    return (f"Clause type: {label}\nClause text:\n\"\"\"\n{text}\n\"\"\"\n"
            "List up to 3 vigilance points a reviewer should check. Return JSON exactly like "
            '{"points": [{"point": "...(max 25 words)", "evidence": "...exact words copied from the clause", "hint": "...(max 25 words)"}]}')


def messages(ct: str, text: str, shots: int):
    label = CFG["clause_types"][ct]
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in SHOTS[ct][:shots]:
        msgs += [{"role": "user", "content": user_prompt(label, ex["clause"])},
                 {"role": "assistant", "content": json.dumps({"points": ex["points"]})}]
    msgs.append({"role": "user", "content": user_prompt(label, text)})
    return msgs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["template", "zeroshot", "fewshot", "lora"], required=True)
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    clauses = pick_clauses(a.split)
    if a.limit:
        clauses = clauses[:a.limit]
    rows = []
    if a.mode == "template":
        for c in clauses:
            rows.append({**c, "mode": "template", "seed": None, "raw": None, "parsed": template_points(c["clause_type"], [c["text"]])})
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        L = CFG["llm"]
        dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
        tok = AutoTokenizer.from_pretrained(L["hub_id"], revision=L["revision"])
        model = AutoModelForCausalLM.from_pretrained(L["hub_id"], revision=L["revision"],
                                                     dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        if a.mode == "lora":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(ROOT / a.adapter)).eval()
        t0 = time.time()
        for seed in CFG["seeds"]:
            for c in clauses:
                torch.manual_seed(seed)
                msgs = messages(c["clause_type"], c["text"], 0 if a.mode in ("zeroshot", "lora") else 1)
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=CFG["max_new_tokens"], do_sample=True, **CFG["sampling"],
                                         pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
                rows.append({**c, "mode": a.mode, "seed": seed, "raw": raw, "parsed": parse_json_output(raw),
                             "prompt_tokens": int(ids["input_ids"].shape[1])})
            print(a.mode, seed, f"{time.time() - t0:.0f}s", flush=True)
        if dev == "cuda":
            print("peak_mib", round(torch.cuda.max_memory_allocated() / 2**20))
    for r in rows:
        ok, why = validate_points(r["parsed"], [r["text"]], r["clause_type"])
        r["accepted_points"], r["rejections"] = ok, why
    p = ROOT / a.out
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    n = len(rows)
    valid = sum(isinstance(r["parsed"], dict) and isinstance(r["parsed"].get("points"), list) for r in rows)
    tot = sum(len(r["parsed"]["points"]) for r in rows if isinstance(r["parsed"], dict) and isinstance(r["parsed"].get("points"), list))
    acc = sum(len(r["accepted_points"]) for r in rows)
    print(json.dumps({"mode": a.mode, "outputs": n, "valid_json_rate": round(valid / n, 3), "points": tot, "accepted": acc,
                      "exact_citation_rate_of_points": round(acc / tot, 3) if tot else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
