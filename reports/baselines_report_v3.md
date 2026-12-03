# Gate 3 — baselines (rules B1, BM25 + rules B2)

Scope: the three CATS categories for the span and presence metrics. Retrieval recall is also reported for the five proposed V1 categories (retrieval needs no rules).
Protocol: rules were written from legal phrasing before viewing validation labels; train is a development check only; BM25 IDF from train chunks; k chosen on validation; test never read.

**Chosen k for B2 (validation): 10.**

## Validation: presence and spans (CATS, contract-level)

| System | Category | Presence P | Presence R | Presence F1 | Span P | Span R | Span F1 | Exact match (matched) | Substring OK | Abstain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 rules | Governing Law | 1.0 | 0.9863 | 0.9931 | 0.3398 | 0.9459 | 0.5 | 0.7571 | 1.0 | 0.0 |
| B1 rules | Expiration Date | 1.0 | 0.3115 | 0.475 | 0.2703 | 0.1408 | 0.1852 | 0.5 | 1.0 | 0.0 |
| B1 rules | Anti-Assignment | 0.98 | 0.8448 | 0.9074 | 0.4896 | 0.4845 | 0.487 | 0.5319 | 1.0 | 0.0 |
| B1 rules | Cap On Liability | 0.9375 | 0.6 | 0.7317 | 0.2571 | 0.1593 | 0.1967 | 0.3889 | 1.0 | 0.0 |
| B1 rules | Termination For Convenience | 0.65 | 0.4333 | 0.52 | 0.4138 | 0.2927 | 0.3429 | 0.3333 | 1.0 | 0.0 |
| B1 rules | Renewal Term | 0.6552 | 0.7308 | 0.6909 | 0.3846 | 0.7143 | 0.5 | 0.75 | 1.0 | 0.0 |
| B1 rules | Audit Rights | 0.9375 | 0.7143 | 0.8108 | 0.5556 | 0.2985 | 0.3883 | 0.55 | 1.0 | 0.0 |
| B1 rules | License Grant | 0.975 | 0.8864 | 0.9286 | 0.6829 | 0.5676 | 0.6199 | 0.381 | 1.0 | 0.0 |
| B2 BM25 k=10 | Governing Law | 1.0 | 0.8904 | 0.942 | 0.4345 | 0.8514 | 0.5753 | 0.746 | 1.0 | 0.0 |
| B2 BM25 k=10 | Expiration Date | 1.0 | 0.2951 | 0.4557 | 0.3 | 0.1268 | 0.1782 | 0.5556 | 1.0 | 0.0 |
| B2 BM25 k=10 | Anti-Assignment | 0.9796 | 0.8276 | 0.8972 | 0.561 | 0.4742 | 0.514 | 0.5217 | 1.0 | 0.0 |
| B2 BM25 k=10 | Cap On Liability | 1.0 | 0.5 | 0.6667 | 0.36 | 0.1593 | 0.2209 | 0.3333 | 1.0 | 0.0 |
| B2 BM25 k=10 | Termination For Convenience | 0.65 | 0.4333 | 0.52 | 0.4286 | 0.2927 | 0.3478 | 0.3333 | 1.0 | 0.0 |
| B2 BM25 k=10 | Renewal Term | 0.7917 | 0.7308 | 0.76 | 0.3846 | 0.7143 | 0.5 | 0.75 | 1.0 | 0.0 |
| B2 BM25 k=10 | Audit Rights | 0.9667 | 0.6905 | 0.8056 | 0.5738 | 0.2612 | 0.359 | 0.5143 | 1.0 | 0.0 |
| B2 BM25 k=10 | License Grant | 0.9688 | 0.7045 | 0.8158 | 0.5397 | 0.2297 | 0.3223 | 0.5294 | 1.0 | 0.0 |

Macro over CATS:

- B1 presence macro F1 0.7572 (95% CI by contract (0.7052, 0.7991)); span macro F1 0.4025
- B2 (k=10) presence macro F1 0.7329 (95% CI (0.685, 0.775)); span macro F1 0.3772

## Validation: choice of k (CATS macro)

| k | Presence macro F1 | Span macro F1 | Presence CI 95% |
|---:|---:|---:|---|
| 1 | 0.523 | 0.2832 | (0.4728, 0.5672) |
| 3 | 0.6531 | 0.3482 | (0.6003, 0.6977) |
| 5 | 0.6921 | 0.3602 | (0.6315, 0.7387) |
| 10 | 0.7329 | 0.3772 | (0.685, 0.775) |

## Validation: retrieval recall (any retrieved chunk fully contains a gold span)

| Category | Positive contracts | k=1 | k=3 | k=5 | k=10 |
|---|---:|---:|---:|---:|---:|
| Governing Law | 73 | 0.4658 | 0.7397 | 0.7945 | 0.8904 |
| Expiration Date | 61 | 0.3934 | 0.6066 | 0.6885 | 0.7705 |
| Anti-Assignment | 58 | 0.6207 | 0.8103 | 0.8621 | 0.9655 |
| Cap On Liability | 50 | 0.4 | 0.58 | 0.66 | 0.78 |
| Termination For Convenience | 30 | 0.3667 | 0.7667 | 0.7667 | 0.9 |
| Renewal Term | 26 | 0.5769 | 0.9231 | 0.9615 | 1.0 |
| Audit Rights | 42 | 0.619 | 0.7857 | 0.8095 | 0.8571 |
| License Grant | 44 | 0.25 | 0.4091 | 0.5227 | 0.6818 |

## Development check on TRAIN (B1 only; not used for any decision)

- B1 presence macro F1 0.7719, span macro F1 0.4375 (rules were read against general phrasing and checked here; not tuned).

## Notes

- Exact-match and token-F1 span metrics use greedy one-to-one matching (token F1 ≥ 0.5). Greedy is an approximation of the optimal assignment; it is stated in the report.
- Abstention is zero by construction: baselines return present or absent only. Uncertainty is a Gate 4 output.
- Substring OK must be 1.0. Any lower value is a bug.
