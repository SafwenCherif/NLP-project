# Gate 6 — error analysis (validation, frozen system)

System analysed: the frozen configuration `configs/final_config.json` (BM25 top-k + reader, hard decision; hash 5e290a1c…3821), run on the **81 validation contracts**, 3 categories (243 contract–category findings). Script: `scripts/error_analysis.py` (nothing is tuned there). Raw errors with texts: `data/processed/errors_val.jsonl` (gitignored); counts: `reports/gate6_error_summary.json`. No method was changed because of this analysis (PLAN §15: the test set has been run; changes would now need to be reported as deviations). The test errors were **not** analysed; that is left to the student's optional reporting step.

## 1. Measured counts (validation)

| Error type | Governing Law | Expiration Date | Anti-Assignment | Total |
|---|---:|---:|---:|---:|
| False positive (says present, gold absent) | 0 | 6 | 1 | 7 |
| False negative (says absent, gold present) | 0 | 0 | 0 | 0 |
| Predicted span not matched to any gold (token F1 < 0.5), with some overlap | 2 | 9 | 6 | 17 |
| Predicted span with no overlap at all with gold | 0 | 0 | 0 | 0 |
| Gold span not matched by any prediction | 1 | 9 | 31 | 41 |
| of which the gold span is in no retrieved chunk | 1 | 2 | 3 | 6 |
| Gold spans / predicted spans | 74 / 75 | 71 / 71 | 97 / 72 | |

**Protocol coverage.** PLAN §16 asks for about 20 errors per type "where the data allows". It does not allow it: there are only 7 false positives, 0 false negatives and 6 retrieval misses on validation, so every one of them was read (the 17 partial spans and the Anti-Assignment unmatched spans were sampled as listed below). 65 error records in total.

## 2. Observations and hypotheses, by group

### Group A — Expiration Date false positives (6 contracts)
- **Observation.** All six predictions are real "termination" or "term" sentences with high margins (6.0 to 14.3). Examples: "The appointment of the Agent hereunder shall terminate upon the earlier to occur of … forty-five (45) days after…" (a bank offering agreement), "If the Offered Shares are not sold by May 26, 2016, this Agreement will terminate…", "The Parties envision the Joint Venture continuing in effect for an indefinite period…". The gold label for these contracts is "no expiration date".
- **Hypothesis (not measured).** CUAD annotators label only an explicit end date or a fixed term; the reader learned the broader wording "terminate / term" and cannot tell a conditional end from an expiration. Some of these may be annotation disagreement rather than model error.
- **Next experiment.** Train with more hard negatives drawn from "terminate upon…" sentences; check with a second reader of the gold labels on these 6 cases.

### Group B — Expiration Date: right area, wrong sentence (about 14 span errors)
- **Observation.** In 4 contracts the gold span is a *definition* located away from the sentence the model chose: gold `"Expiration Date" means March 31, 2020.` vs prediction "…shall expire on the Expiration Date"; gold `"Contract Period" shall mean … through December 31, 2012` vs "The Term … shall be for the Contract Period"; `"Launch Date" means…`; and a preamble "…through February 16, 2019 (the "Initial Term")" vs "…the duration of the Initial Term". In about 8 other contracts there are several term-related sentences (initial term, renewal, termination for convenience) and the model picks a different one from the annotator (Ceres twice, Nexstar, Magenta, Phasebio, DrKoop twice, Verizon, Federated).
- **Hypothesis.** The answer depends on a definition or a date elsewhere in the contract; a single 256-token window cannot link the two. Where several sentences qualify, which one counts is partly an annotator convention.
- **Next experiment.** Add a second retrieval query for definitions of the term; or merge the predicted sentence with its referenced definition by a rule. (Not done.)

### Group C — Anti-Assignment: missed additional spans (31 gold spans)
- **Observation.** Anti-Assignment gold has 97 spans in 58 positive contracts (up to 5 per contract); the system outputs 72. 23 contracts have two or more gold spans and the system outputs two or more spans in only 9 of them. For the 31 unmatched gold spans, **25 have a candidate with token F1 ≥ 0.5 in the cached 5-best list**, but in 21 of those 25 its margin was below the span threshold (14.0); the other 4 were above it and were dropped by the overlap or per-chunk rules. Margins of the 21 are mostly 3 to 13 (three are far negative). 20 of the 31 are in contracts with three or more gold spans. Presence for this category is nearly perfect (F1 0.99): the problem is the spans, not the decision.
- **Hypothesis.** The single span threshold per category (tuned for span F1 on validation) favours precision; contracts with several assignment clauses (assignment by one party, by the other, change of control, void-if-not-consented) need a lower bar for additional spans. The in-sample tuning shows no better setting on a global threshold, so a per-rank threshold (a stricter one for the first span, a looser one for the others) is the natural next experiment.
- **Next experiment.** Separate thresholds for the first and the following spans; evaluate by cross-validation on validation before any new test run (the test run counts as spent; a new method would be reported as a post-hoc improvement).

### Group D — Anti-Assignment: partial matches (6) and one false positive
- **Observation.** Gold mixes "assign" with sibling concepts: subcontracting, delegation, use of an Affiliate, sale of an interest, and termination upon assignment; the model picks the nearest sentence ("Any attempted assignment … shall be void" vs gold about subcontracting without consent). One pair is a **reversed party**: gold "The Franchisee shall **not** be entitled to assign … without the consent of the Franchisor", prediction "The Franchisor shall be entitled to assign … without the consent of the Franchisee" (token F1 0.986, so counted as near-match by the metric although the meaning is opposite). The one false positive is "Party A cannot transfer or mortgage the CDQ … systems without the consent of Party B" (an asset transfer, not an assignment of the contract; margin 10.5 and flagged *uncertain* by the band).
- **Hypothesis.** Token-F1 matching cannot see polarity or which party is restricted; the reader may not either.
- **Next experiment.** Add a polarity-aware check in the evaluation (a manual review of the predicted spans of this category); do not claim token F1 as a measure of legal correctness.

### Group E — Governing Law (3 errors)
- **Observation.** Two prediction boundary differences ("…State of New York without regard…" vs gold with ", United States of America,"; a longer prediction that continues past the gold clause) and one gold fragment `state.` that is the end of a sentence broken by a page footer ("Source: RAND WORLDWIDE INC, 8-K/A…") inside the contract text; the model returned the sentence up to the footer.
- **Hypothesis.** Page-footer text inside sentences splits some clauses; the gold sometimes marks only the trailing fragment. These are annotation and layout effects, not model failures.

### Group F — Retrieval misses (6 gold spans; 1 + 2 + 3)
- **Observation.** Only 6 of 242 gold spans lie in no retrieved chunk. This is small because k is large (80, 80, 160). Spans longer than the 256-token chunk also cannot be matched (2 gold spans over 1,000 characters).
- **Interpretation.** Retrieval is not the bottleneck at the chosen k; it also explains why BM25 gives no gain over reading every chunk.

## 3. The band ("uncertain") on these errors (measured)
At the chosen band (4.0 logits) 12 of 243 findings (4.9 %) are flagged. Of the 7 false positives, 2 are flagged: one Expiration Date (TRANSPHORM, margin 5.98) and the Anti-Assignment one. So the flag catches 2 of 7 false positives; the other five have high margins (8.6 to 14.3). Margins alone do not separate the Expiration Date false positives from the true positives.

## 4. What this means for the report
1. State plainly that presence is almost solved on these categories (validation F1 0.98), and that the weak part is **span quality for multi-span and definition-dependent clauses**.
2. Report the reversed-party example as a limit of the token-F1 metric.
3. Group C is the only error group with a measured, cheap fix; it is a post-test change, so it is listed as future work and not applied.
4. Sample sizes are small (7 false positives, 0 false negatives on 81 contracts): do not quote percentages of error types.
