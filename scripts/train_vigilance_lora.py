"""Optional extension, approach (c): QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on vigilance cards (TRAIN clauses only).

  .venv/bin/python -I scripts/train_vigilance_lora.py --out checkpoints/vigilance_lora [--cards path/to/vigilance_cards_done.json] [--max-steps N]

Cards: if --cards is given (human-reviewed cards, JSON list of {clause_type, text, points}), they are used first;
the rest of the training set is filled with TEMPLATE cards (approach a) built from other TRAIN clauses and clearly
labelled as such in the run record. 4-bit NF4 base, LoRA r=16 on attention projections, sequence length <= 512,
batch 1 with accumulation 8, gradient checkpointing, fp16 autocast. Loss only on the answer tokens.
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
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

import vigilance_generate as G  # noqa: E402
from contractlens.vigilance.points import template_points, validate_points  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/vigilance_lora")
    ap.add_argument("--cards", default=None)
    ap.add_argument("--per-type", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    L = G.CFG["llm"]
    G.CFG["train_cards_per_type"] = a.per_type
    clauses = G.pick_clauses("train")                       # TRAIN split only
    human = {}
    if a.cards:
        for c in json.loads(Path(a.cards).read_text()):
            human[(c["clause_type"], c["text"])] = c["points"]
    tok = AutoTokenizer.from_pretrained(L["hub_id"], revision=L["revision"])
    data, src = [], {"human": 0, "template": 0, "too_long": 0}
    for c in clauses:
        pts = human.get((c["clause_type"], c["text"]))
        kind = "human"
        if pts is None:
            pts, kind = template_points(c["clause_type"], [c["text"]])["points"], "template"
        ok, _ = validate_points({"points": pts}, [c["text"]], c["clause_type"])
        if not ok:
            continue
        msgs = G.messages(c["clause_type"], c["text"], 0) + [{"role": "assistant", "content": json.dumps({"points": ok})}]
        prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        full = prompt + msgs[-1]["content"] + "<|im_end|>"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        if len(f_ids) > a.max_len:
            src["too_long"] += 1
            continue
        data.append((f_ids, len(p_ids)))
        src[kind] += 1
    print("training examples", len(data), src, flush=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                           bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(L["hub_id"], revision=L["revision"], quantization_config=q, device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    steps_per_epoch = math.ceil(len(data) / a.accum)
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.1 * total))
    lr_at = lambda s: a.lr * (s + 1) / warm if s < warm else a.lr * max(0.0, (total - s) / max(1, total - warm))
    model.train()
    t0, step, losses = time.time(), 0, []
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        run, n = 0.0, 0
        for bi, i in enumerate(order):
            ids, plen = data[i]
            x = torch.tensor([ids], device="cuda")
            y = x.clone()
            y[0, :plen] = -100
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=x, labels=y).loss
            scaler.scale(loss / a.accum).backward()
            run += float(loss.detach())
            n += 1
            if (bi + 1) % a.accum == 0 or bi == len(order) - 1:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    losses.append({"epoch": ep + 1, "step": step, "loss": round(run / n, 4), "elapsed_s": round(time.time() - t0)})
                    print(losses[-1], flush=True)
                    run, n = 0.0, 0
                if a.max_steps and step >= a.max_steps:
                    break
        if a.max_steps and step >= a.max_steps:
            break
    model.save_pretrained(str(out))
    rec = {"base": L, "args": vars(a), "examples": len(data), "sources": src, "trainable_params": n_train, "steps": step,
           "total_steps_planned": total, "losses": losses, "seconds": round(time.time() - t0),
           "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "quantisation": "NF4 4-bit, double quant, fp16 compute",
           "note": "template cards are agent-generated (approach a); human cards only if --cards was given"}
    (out / "train_run.json").write_text(json.dumps(rec, indent=1))
    print("done", {k: rec[k] for k in ("examples", "steps", "seconds", "peak_allocated_mib", "trainable_params")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
