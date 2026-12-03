# Vigilance points: quality scoring by an AI judge (stand-in for the human evaluation)

**Important limit.** The proposal asks for blind scoring by at least two human annotators with an agreement measure. No human annotators were available, so the 90 blind items
(30 per system: template, zero-shot Qwen2.5-1.5B, QLoRA adapter; 15 test clauses per clause type) were scored once by an AI judge (the assistant that wrote the code), who saw the anonymised sheet
without the system labels (the key was opened only after scoring). This is **not** a human evaluation, it is **a single scorer** (no kappa can be computed), and an AI judge may be biased
(for example towards fluent text). Treat the numbers as indicative only. The blind page and the analysis script are ready, so a human evaluation can replace this later.

Rubric (1-5): fidelity to the clause, relevance for a reviewer, actionability of the hint, absence of unfounded legal claims (5 = none). An output with no points scores fidelity 5, relevance 1, actionability 1, no-legal-claims 5.
Scores: `reports/vigilance_ai_judge_scores.json`; analysis: `scripts/vigilance_score_analysis.py` (means per system).

| System (30 items each) | Fidelity | Relevance | Actionability | No unfounded legal claims |
|---|---:|---:|---:|---:|
| (a) template | 3.90 | 3.23 | 2.77 | 5.00 |
| (b) zero-shot Qwen2.5-1.5B | 3.33 | 2.07 | 1.83 | 4.60 |
| (c) QLoRA adapter | 3.93 | 2.77 | 2.30 | 5.00 |

Observations (from reading all 90 items):
- Templates are safe and usually correct when they fire (notice periods, excluded losses, who may terminate) but they are generic, and the fallback "no standard feature recognised" is useless for clauses such as claim time limits.
- Zero-shot output sometimes asks pedantic questions ("Is 'any kind' clear?"), invents problems (a 150-day period called "unclear") and twice makes unfounded legal statements ("30 days is insufficient", "may not be legally binding").
- The adapter keeps the template style and removes the legal-claim problem, but often returns no point at all (relevance and actionability fall) and shows the same limits as the template.
- None of the three produces genuinely expert negotiation advice; the adapter was trained on template cards, so it cannot go beyond them.
