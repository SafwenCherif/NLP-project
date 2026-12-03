# Gate 2 — chunking report

Chosen window: **256 wordpieces**, overlap 64 (configs/chunking.json).
Question budget: longest CUAD question is 102 tokens; reader max_seq_len 384 leaves 279 tokens for a chunk ([CLS] question [SEP] chunk [SEP]). Candidates excluded by the budget: [320, 384].
Questions longer than 61 tokens rule out a 320 window: Exclusivity (102), Change Of Control (80), Most Favored Nation (79), Rofr/Rofo/Rofn (75), Post-Termination Services (70), Source Code Escrow (68), No-Solicit Of Employees (67), Uncapped Liability (67), Covenant Not To Sue (63).

Invariants on all 509 contracts in the splits for the chosen window (the D2-dropped duplicate copy is excluded): text slices wrong = 0, coverage gaps = 0.

## Candidates (selection on validation only)

| Window | Chunks | Chunks/contract min/median/max | Val fully-contained | Train fully-contained | Test fully-contained (report only) | Val none | V0 val fully |
|---:|---:|---|---:|---:|---:|---:|---:|
| 256 | 32383 | [1, 39, 473] | 0.9345 (2212/2367) | 0.9485 | 0.9444 | 0 | 0.9835 |
| 320 (exceeds budget; info only) | 24236 | [1, 29, 347] | 0.9497 (2248/2367) | 0.9653 | 0.9633 | 0 | 0.9752 |
| 384 (exceeds budget; info only) | 19270 | [1, 23, 280] | 0.9713 (2299/2367) | 0.9716 | 0.9686 | 0 | 0.9793 |

Span counts: train: 8799, val: 2367, test: 2643

Spans not fully inside any chunk are either longer than the window or cross a window edge. The overlap lets most cross-edge spans fit in the next window; the rest are listed under decision D4 (PLAN section 11).

Note: test coverage is printed for information. It did not influence the choice.
