"""Prompt construction for the vigilance points (shared by the scripts and the app)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CFG = json.loads((ROOT / "configs/vigilance.json").read_text())
SHOTS = json.loads((ROOT / "configs/vigilance_fewshot.json").read_text())
SYSTEM = ("You help a human reviewer read contract clauses. You never give legal advice and never say what the law requires. "
          "You only point at what the clause text says or leaves open. Answer with JSON only.")


def user_prompt(label: str, text: str) -> str:
    return (f"Clause type: {label}\nClause text:\n\"\"\"\n{text}\n\"\"\"\n"
            "List up to 3 vigilance points a reviewer should check. Return JSON exactly like "
            '{"points": [{"point": "...(max 25 words)", "evidence": "...exact words copied from the clause", "hint": "...(max 25 words)"}]}')


def messages(clause_type: str, text: str, shots: int):
    label = CFG["clause_types"][clause_type]
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in SHOTS[clause_type][:shots]:
        msgs += [{"role": "user", "content": user_prompt(label, ex["clause"])},
                 {"role": "assistant", "content": json.dumps({"points": ex["points"]})}]
    msgs.append({"role": "user", "content": user_prompt(label, text)})
    return msgs
