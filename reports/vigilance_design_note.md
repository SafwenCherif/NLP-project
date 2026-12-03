# Vigilance points and negotiation hints: design note (optional extension)

Status: design only. Nothing in this extension changes the core classifier, its thresholds or its test results.
The extension takes a finding the core already produced (clause type + evidence span) and writes a few short
vigilance points for a human reviewer. It is decision support, not legal advice, and never an accept/reject decision.

## Scope (minimal version)
Two negotiable clause types: **Cap On Liability** and **Termination For Convenience** (support in CUAD: 181 and 123 train
contracts; both have meaningful negotiation levers: amount and carve-outs of a cap; who may terminate, notice length, fees).

## Output contract (all three approaches)
```json
{"clause_type": "cap_on_liability",
 "points": [{"point": "short vigilance point (<= 30 words)",
             "evidence": "exact quote copied from the evidence span",
             "hint": "optional negotiation hint (<= 30 words)"}]}
```
Hard rule: every point must cite an `evidence` string that is an exact substring of the evidence span(s) the core produced.
A point without a valid citation is rejected automatically before a human sees it. Output that is not valid JSON is also rejected.
The hint must not state what the law is ("this is illegal", "courts will"); it may only point at what the text does or does not say.

## Three approaches, compared exactly as the proposal asks
| | (a) template baseline | (b) base small LLM, zero / few shot | (c) same LLM fine-tuned with LoRA/QLoRA |
|---|---|---|---|
| Model | none | Qwen2.5-1.5B-Instruct (Apache-2.0), local, 4-bit or fp16 | same model + LoRA adapter |
| How points are made | hand-written regex features and sentence templates per clause type; the quote is the matching substring | prompt with the clause text and 0 or 3 hand-written examples; JSON requested | trained on hand-written vigilance cards (train contracts only) |
| Strength | no hallucination by construction, fully reproducible | flexible wording | learns the house style and the citation habit |
| Risk | rigid, misses unusual wording | invents facts, bad JSON, bad quotes | overfits a few dozen cards; needs human cards |
| Needs from the student | nothing | nothing | writing or reviewing cards |

Model choice: Qwen2.5-1.5B-Instruct. Alternatives rejected: Qwen2.5-3B (research licence, not free for all uses), Llama 3.2 1B/3B (community licence with
acceptable-use restrictions), Phi-3.5-mini 3.8B (above the 3B ceiling), any 7B model (excluded by the project rules). Hub download pinned by revision, licence recorded.

## Memory and training plan (RTX 2050, 4 GB)
Sequence length at most 512 tokens, batch 1 with gradient accumulation, 4-bit base (NF4) with LoRA rank 8-16 on attention projections, gradient checkpointing.
A memory smoke test comes first (same method as the reader's). 1.5B at 4-bit is about 1.2 GB of weights; the expected total is under 3 GB. If it does not fit, the fallback is fp16 inference for (a)/(b) only, and (c) is reported as a negative result.
New dependencies for (c) only: `peft` (LoRA), `bitsandbytes` (4-bit), `accelerate`. Approaches (a) and (b) need no new package beyond what is installed.

## Instruction data (for (c) and for the few-shot examples)
- Only TRAIN contracts. Test contracts are never used to build cards, prompts or examples.
- Cards are hand-written: for each train evidence span a few points (point, exact quote, hint). A few dozen per clause type (target 40 per type, 80 in total).
- No external teacher model sees contract text. A local teacher is allowed only if its licence permits generating training data; none is planned.
- Negotiation guidance must come from the cards' author (own words) or from public guides cited with their licence in the card file. No guide is copied without a licence.
- Human time needed: about 5 minutes per card with pre-filled drafts (see `scripts/prepare_vigilance_material.py`), so roughly 6-7 hours for 80 cards. This can be reduced to 20 cards per type if the student prefers; the report then says so.

## Evaluation (the proposal's rules)
- Test material: 40 clauses from the TEST split (20 per clause type) drawn with a fixed seed, outputs of (a), (b), (c) shuffled and anonymised (blind).
- Grid (1-5 each): fidelity to the clause, relevance, actionability, absence of unfounded legal claims.
- At least two human annotators (the student plus a second person), agreement measured with weighted Cohen's kappa.
- Automatic metrics: valid-JSON rate, exact-citation rate, share of points auto-rejected, stability over 3 sampling seeds (agreement of points across seeds). Generation-faithfulness metrics apply to this extension only.
- If fine-tuning fails or the cards are insufficient, (a) and (b) are reported and the negative result for (c) is stated.

## What the agent can do alone, and what needs the student
Alone: (a), (b) with their automatic metrics, the card templates with pre-filled drafts, the evaluation sheet and the analysis scripts.
Needs the student: writing or correcting the cards for (c), scoring the blind sheet, and finding a second annotator.

## Results so far (automatic metrics; 40 test clauses, 3 sampling seeds for the LLM modes; `reports/vigilance_auto_metrics.json`)
| System | Valid JSON | Points with an exact quote | Accepted points per clause | Clauses with at least one accepted point | Seed stability (Jaccard of quotes) |
|---|---:|---:|---:|---:|---:|
| (a) template | 1.00 | 1.00 | 1.45 | 1.00 | deterministic |
| (b) zero-shot, Qwen2.5-1.5B | 0.85 | 0.56 | 1.39 | 0.70 | 0.28 |
| (b) one-shot | 0.37 | 0.68 | 0.70 | 0.31 | 0.05 |
| (c) QLoRA adapter | 0.99 | 0.85 | 0.93 | 0.86 | 0.80 |

QLoRA run: 4-bit NF4 base, LoRA rank 16 on q/k/v/o (4.36 M trainable parameters), 237 TRAIN clauses, 3 epochs, 90 optimiser steps, 396 s, peak 2,960 MiB on the RTX 2050 (4 GB), seed 42. The training targets are the template cards (agent-generated, not human-reviewed): the adapter therefore learns to imitate approach (a) and the evaluation measures how well a small model can do that, not whether it adds expert knowledge. Human-reviewed cards, when available, are used by `scripts/train_vigilance_lora.py --cards`.
Quality (fidelity, relevance, actionability, no unfounded legal claims) is NOT measured yet: it needs the blind human scoring (`scripts/prepare_vigilance_material.py eval`, `scripts/vigilance_score_analysis.py`).
