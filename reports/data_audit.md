# Gate 1 data audit — CUAD v1

Generated (UTC): 2026-12-02T21:49:07+00:00. Script: `scripts/audit_cuad.py`. Tokenizer: `microsoft/deberta-v3-small` @ `a36c739020e01763fe789b4b85e2df55d6180012`.

**Gate 1 result: PASS**. Core gates: A1–A4, A7–A9, A11, A12 must pass; A5, A6, A16, A17 must have recorded decisions. A10 is information only.

## Contents
1. Gate checklist (A1–A18)
2. Scope and sources
3. Parsing and schema
4. Canonicalisation and grouping
5. Offset validation
6. Serialisation consistency
7. Title overlap
8. Category support (all 41)
9. Duplicates and near-duplicates
10. Validation split and V1 candidates
11. Context and token lengths
12. TXT and PDF versus JSON
13. Decisions and open items

## Gate checklist (PLAN.md section 8)

| ID | Status | Detail |
|---|---|---|
| A1 | PASS | 4 files parse, version aok_v1.0, SHA-256 matches pin |
| A2 | PASS | offset mismatches: 0 of 27646 spans across the three distinct JSON files (the GitHub combined copy is byte-identical and was checked as well) |
| A3 | PASS | train 16728/16728 and test 4182/4182 (title, category) groups identical to combined, including no-answer groups |
| A4 | PASS | train∩test titles = 0; validation∩test = 0 |
| A5 | DECIDED D1 (kept, documented) | cross-split pairs >= 0.5: 1; see section 9 of PLAN.md. Top: ('IdeanomicsInc_20151124_8-K_EX-10.2_9354744_EX-10.2_Content License Agreement', 'IdeanomicsInc_20160330_10-K_EX-10.26_9512211_EX-10.26_Content License Agreement', 0.7109) |
| A6 | DECIDED D2 (merged) | train exact-duplicate clusters: 1 (merged into 1 contract); test: 0; combined: 1 |
| A7 | PASS | contract PDFs on disk: 510 |
| A8 | PASS | contract TXTs on disk: 200 |
| A9 | PASS | TXT exactly equal to JSON context: 200/200 |
| A10 | INFO (not a gate) | PDF stems matched 506; equal after whitespace 7, after typography fold 13; 8-gram coverage min/median/max [0.1295, 0.9864, 1.0] |
| A11 | PASS | V0 test positive contracts: Governing Law 83, Expiration Date 78, Anti-Assignment 72 |
| A12 | PASS | V0 train: Governing Law 280, Expiration Date 273, Anti-Assignment 244; val: Governing Law 73, Expiration Date 61, Anti-Assignment 58 |
| A13 | PASS (reported) | multi-span rates in section 6 of the report |
| A14 | PASS (reported) | impossible rates in section 6 of the report |
| A15 | PASS (reported) | context chars min/median/max 645/33143/338211 |
| A16 | PASS (measured) | contracts over 320/384/512 tokens: 0.9863/0.9784/0.9667 (fraction) |
| A17 | DECIDED D4(a) (count + exclude from extractive training) | gold spans over 384 wordpieces: 40 of 13809; over 320: 91 |
| A18 | PASS | label XLSX 28, PDF 510, TXT 200 |

## 2. Scope and sources

| File | Bytes | SHA-256 | Pin matches | Version | Documents |
|---|---:|---|:---:|---|---:|
| `data/raw/huggingface/CUAD_v1/CUAD_v1.json` | 40,128,638 | `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae` | yes | aok_v1.0 | 510 |
| `data/raw/github_splits/CUADv1.json` | 40,128,638 | `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae` | yes | aok_v1.0 | 510 |
| `data/raw/github_splits/train_separate_questions.json` | 35,065,844 | `7de21d2bb741ac939e2a839ef9640634a5e0f9f40ea2b82c6833baf7db33dab4` | yes | aok_v1.0 | 408 |
| `data/raw/github_splits/test.json` | 7,378,232 | `007b6a40b0c65247f881627375c3d2e9b6aeeb5dfa89957494feed0765a1a073` | yes | aok_v1.0 | 102 |

Counts on disk: {"contract_pdfs": 510, "contract_txts": 200, "label_group_xlsx": 28, "master_clauses_csv_rows_incl_header": 511}

## 3. Parsing and schema

| File | Records | Answerable | Impossible | Records with >1 span | Spans | Duplicate ids | Offset mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| hub_combined | 20910 | 6702 | 14208 | 2605 | 13823 | 0 | 0 |
| gh_combined | 20910 | 6702 | 14208 | 2605 | 13823 | 0 | 0 |
| train_separate | 22450 | 11180 | 11270 | 0 | 11180 | 0 | 0 |
| test | 4182 | 1244 | 2938 | 482 | 2643 | 0 | 0 |

Offset check: `context[answer_start:answer_start+len(text)] == text`. A span that fails is logged (count and examples) and excluded from labels; nothing failed in this run.

## 4. Canonicalisation and grouping

- Row = one (contract title, category) group, with every gold span kept (PLAN section 7). Indexed ids `<title>__<Category>_<n>` are grouped by stripping `_<n>` in the split file only.
- Contexts are stored once in `data/processed/contexts.jsonl`; rows reference the title.
- Rows written: train+val 16687, test 4182, combined (EDA) 20910.
- Canonical files are in `data/processed/` (gitignored, derived from raw CUAD).

## 5. Offset validation

See section 3. Mismatch examples (combined): `[]`

## 6. Serialisation consistency

| Comparison | Groups in split | Groups in combined (same titles) | Identical span sets | Spans (split) | Spans (combined) |
|---|---:|---:|---:|---:|---:|
| train_separate vs combined | 16728 | 16728 | 16728 | 11180 | 11180 |
| test vs combined | 4182 | 4182 | 4182 | 2643 | 2643 |

Hub `CUAD_v1.json` and GitHub `CUADv1.json` identical gold spans: True.

## 7. Title overlap

- train ∩ test titles: **0**
- combined ∩ train: 408; combined ∩ test: 102 (combined is the union; never used as training data).
- validation ∩ test: 0 (validation is drawn from train titles only).

## 8. Category support (all 41 categories)

Contract-level positives = contracts with at least one gold span. Train = after decision D2 and excluding validation. Impossible rate = share of contracts with no span.

| Category | Train | Val | Test | Train multi-span | Test multi-span | Train spans | Impossible rate (train) | In V0 | In V1 proposal |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| Affiliate License-Licensee | 40 | 7 | 12 | 15 | 6 | 74 | 0.8773 |  |  |
| Affiliate License-Licensor | 14 | 3 | 6 | 9 | 4 | 44 | 0.9571 |  |  |
| Agreement Date | 298 | 78 | 93 | 6 | 0 | 304 | 0.0859 |  |  |
| Anti-Assignment | 244 | 58 | 72 | 107 | 28 | 420 | 0.2515 | yes |  |
| Audit Rights | 134 | 42 | 38 | 85 | 24 | 404 | 0.589 |  | yes |
| Cap On Liability | 181 | 50 | 44 | 106 | 28 | 441 | 0.4448 |  | yes |
| Change Of Control | 78 | 17 | 26 | 48 | 15 | 159 | 0.7607 |  |  |
| Competitive Restriction Exception | 49 | 11 | 16 | 17 | 8 | 78 | 0.8497 |  |  |
| Covenant Not To Sue | 62 | 14 | 24 | 27 | 10 | 108 | 0.8098 |  |  |
| Document Name | 326 | 81 | 102 | 10 | 0 | 336 | 0.0 |  |  |
| Effective Date | 253 | 66 | 70 | 37 | 14 | 293 | 0.2239 |  |  |
| Exclusivity | 121 | 26 | 33 | 66 | 21 | 260 | 0.6288 |  |  |
| Expiration Date | 273 | 61 | 78 | 31 | 5 | 312 | 0.1626 | yes |  |
| Governing Law | 280 | 73 | 83 | 19 | 5 | 299 | 0.1411 | yes |  |
| Insurance | 102 | 32 | 32 | 75 | 21 | 332 | 0.6871 |  |  |
| Ip Ownership Assignment | 73 | 27 | 23 | 47 | 15 | 182 | 0.7761 |  |  |
| Irrevocable Or Perpetual License | 43 | 14 | 13 | 24 | 4 | 116 | 0.8681 |  |  |
| Joint Ip Ownership | 28 | 11 | 7 | 11 | 4 | 62 | 0.9141 |  |  |
| License Grant | 161 | 44 | 50 | 105 | 30 | 494 | 0.5061 |  | yes |
| Liquidated Damages | 37 | 10 | 14 | 18 | 5 | 79 | 0.8865 |  |  |
| Minimum Commitment | 106 | 27 | 32 | 63 | 20 | 276 | 0.6748 |  |  |
| Most Favored Nation | 21 | 4 | 3 | 7 | 0 | 31 | 0.9356 |  |  |
| No-Solicit Of Customers | 20 | 7 | 7 | 9 | 4 | 31 | 0.9387 |  |  |
| No-Solicit Of Employees | 39 | 9 | 10 | 13 | 4 | 56 | 0.8804 |  |  |
| Non-Compete | 80 | 16 | 23 | 39 | 12 | 160 | 0.7546 |  |  |
| Non-Disparagement | 26 | 5 | 7 | 14 | 4 | 43 | 0.9202 |  |  |
| Non-Transferable License | 95 | 21 | 22 | 48 | 8 | 215 | 0.7086 |  |  |
| Notice Period To Terminate Renewal | 76 | 19 | 16 | 6 | 2 | 83 | 0.7669 |  |  |
| Parties | 326 | 80 | 102 | 326 | 101 | 1614 | 0.0 |  |  |
| Post-Termination Services | 117 | 36 | 29 | 57 | 15 | 265 | 0.6411 |  |  |
| Price Restrictions | 10 | 5 | 0 | 4 | 0 | 20 | 0.9693 |  |  |
| Renewal Term | 124 | 26 | 26 | 20 | 3 | 151 | 0.6196 |  | yes |
| Revenue/Profit Sharing | 95 | 36 | 35 | 57 | 22 | 235 | 0.7086 |  |  |
| Rofr/Rofo/Rofn | 54 | 14 | 17 | 40 | 12 | 234 | 0.8344 |  |  |
| Source Code Escrow | 10 | 2 | 1 | 8 | 1 | 44 | 0.9693 |  |  |
| Termination For Convenience | 123 | 30 | 29 | 33 | 9 | 163 | 0.6227 |  | yes |
| Third Party Beneficiary | 21 | 5 | 6 | 2 | 2 | 23 | 0.9356 |  |  |
| Uncapped Liability | 75 | 23 | 13 | 26 | 2 | 119 | 0.7699 |  |  |
| Unlimited/All-You-Can-Eat-License | 11 | 3 | 3 | 4 | 1 | 22 | 0.9663 |  |  |
| Volume Restriction | 52 | 13 | 17 | 22 | 10 | 98 | 0.8405 |  |  |
| Warranty Duration | 50 | 15 | 10 | 25 | 3 | 119 | 0.8466 |  |  |

Document Name and Parties are near-universal structural fields, not clause findings (PLAN section 6.5); they are reported but not candidates.

## 9. Duplicates and near-duplicates

- Exact duplicates (identical context): train 1 cluster(s), test 0, combined 1.
  - D2 merged `['ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT(1)']` into `ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT`. Disagreeing categories:
    - Anti-Assignment: spans per copy {'ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT': 0, 'ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT(1)': 1}, union 1
    - Exclusivity: spans per copy {'ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT': 0, 'ADUROBIOTECH,INC_06_02_2020-EX-10.7-CONSULTING AGREEMENT(1)': 1}, union 1
- Cross-split near-duplicates (8-gram Jaccard ≥ 0.5): 1: [('IdeanomicsInc_20151124_8-K_EX-10.2_9354744_EX-10.2_Content License Agreement', 'IdeanomicsInc_20160330_10-K_EX-10.26_9512211_EX-10.26_Content License Agreement', 0.7109)]
- Top cross-split pairs (any score ≥ 0.2): [('IdeanomicsInc_20151124_8-K_EX-10.2_9354744_EX-10.2_Content License Agreement', 'IdeanomicsInc_20160330_10-K_EX-10.26_9512211_EX-10.26_Content License Agreement', 0.7109), ('GALERATHERAPEUTICS,INC_02_14_2020-EX-99.A-JOINT FILING AGREEMENT', 'TALLGRASSENERGY,LP_02_20_2020-EX-99.26-JOINT FILING AGREEMENT', 0.3756), ('PaperexchangeComInc_20000322_S-1A_EX-10.4_5202103_EX-10.4_Co-Branding Agreement', 'NeoformaInc_19991202_S-1A_EX-10.26_5224521_EX-10.26_Co-Branding Agreement', 0.2492), ('WOMENSGOLFUNLIMITEDINC_03_29_2000-EX-10.13-ENDORSEMENT AGREEMENT', 'WOMENSGOLFUNLIMITEDINC_03_29_2000-EX-10.13-ENDORSEMENT AGREEMENT - Intellectual Property Rights                 Confidentiality and Non-Use Obligations Agreement', 0.2072)]
- Within-train near-duplicate pairs ≥ 0.5 (after D2): [('ChinaRealEstateInformationCorp_20090929_F-1_EX-10.32_4771615_EX-10.32_Content License Agreement', 'LejuHoldingsLtd_20140121_DRS (on F-1)_EX-10.26_8473102_EX-10.26_Content License Agreement1', 0.8895), ('ARMSTRONGFLOORING,INC_01_07_2019-EX-10.2-INTELLECTUAL PROPERTY AGREEMENT', 'ArmstrongFlooringInc_20190107_8-K_EX-10.2_11471795_EX-10.2_Intellectual Property Agreement', 0.8147), ('NETGEAR,INC_04_21_2003-EX-10.16-AMENDMENT TO THE DISTRIBUTOR AGREEMENT BETWEEN INGRAM MICRO AND NETGEAR', 'NETGEAR,INC_04_21_2003-EX-10.16- AMENDMENT #2 TO THE DISTRIBUTION AGREEMENT', 0.6082), ('SIBANNAC,INC_12_04_2017-EX-2.1-Strategic Alliance Agreement', 'INTELLIGENTHIGHWAYSOLUTIONS,INC_01_18_2018-EX-10.1-Strategic Alliance Agreement', 0.5957), ('SEPARATEACCOUNTIIOFAGL_05_02_2011-EX-99.(J)(4)-UNCONDITIONAL CAPITAL MAINTENANCE AGREEMENT', 'VARIABLESEPARATEACCOUNT_04_30_2014-EX-13.C-UNCONDITIONAL CAPITAL MAINTENANCE AGREEMENT', 0.5145)]
- Long paragraphs (≥200 chars) shared verbatim between test and train: 7 test contracts. Information only; boilerplate clauses are expected to repeat.
- D1 (decided by the student): the train neighbour of the near-duplicate test contract is kept in train. Results must be reported with and without that test contract (PLAN section 9).

## 10. Validation split and V1 candidates

- Seed **42** (first of 1 tried, starting at 42). Clusters: 402 (5 with more than one title). Split counts: {'train': 326, 'val': 81, 'test': 102}.
- Validation V0 positive contracts: {'Governing Law': 73, 'Expiration Date': 61, 'Anti-Assignment': 58} (rule: ≥ 15 each).
- Split written to `configs/splits/split_v1.json`. It was chosen using train labels only.

V1 proposal (PLAN section 10), support by split:

| Category | Train | Val | Test |
|---|---:|---:|---:|
| Cap On Liability | 181 | 50 | 44 |
| Termination For Convenience | 123 | 30 | 29 |
| Renewal Term | 124 | 26 | 26 |
| Audit Rights | 134 | 42 | 38 |
| License Grant | 161 | 44 | 50 |

## 11. Context and token lengths

- Context characters (510 contracts): min 645, median 33,143, max 338,211.
- Context tokens with `microsoft/deberta-v3-small` (510 contracts): min/median/max [162, 6447, 77251].
- Share of contracts longer than each length: 256 tokens: 0.9941, 320 tokens: 0.9863, 384 tokens: 0.9784, 512 tokens: 0.9667.
- Approximate windows at 320 wordpieces with 64 overlap, all 510 contracts: 20985.
- Gold spans tokenised alone: 13809 spans; median/p95/max [38, 152, 1158]; spans longer than each length: 256: 168, 320: 91, 384: 40, 512: 8.
- Span lengths are measured standalone; in context they can be slightly longer.

## 12. TXT and PDF versus JSON

- TXT: 200 of 200 matched TXT files are exactly equal to the JSON context (TXT files on disk: 200).
- PDF files on disk: 510; filename stems matching a JSON title: 506.
- Whitespace-normalised equal: 7; equal after typography fold: 13.
- 8-gram coverage of JSON context in PDF text (min/median/max): [0.1295, 0.9864, 1.0].
- JSON titles with no matching PDF stem: ['ELECTRAMECCANICA VEHICLES CORP. - Manufacturing Agreement', 'HarpoonTherapeuticsInc_20200312_10-K_EX-10.18_12051356_EX-10.18_Development Agreement', 'NETGEAR,INC_04_21_2003-EX-10.16-AMENDMENT TO THE DISTRIBUTOR AGREEMENT BETWEEN INGRAM MICRO AND NETGEAR', 'Principal Life Insurance Company - Broker Dealer Marketing and Servicing Agreement'].
- pdftotext failures: 0.
- Conclusion: PDF text is close to but not the same string as the labelled context. Do not train on PDF text; offset mapping is Gate 2 work (PLAN section 18).

## 13. Decisions and open items

- **D1 (kept in train, student decision):** Ideanomics 2016 10-K contract remains in train; sensitivity reporting with and without the test contract `IdeanomicsInc_20151124_8-K…`.
- **D2 (merged; chosen by the assistant at the student's request, to be reviewed by the student):** ADUROBIOTECH duplicate pair becomes one contract with the union of spans; disagreements logged above.
- Within-train near-duplicates (≥ 0.5) are not merged. They are kept whole inside one split by the validation clustering (section 10), so they cannot straddle train and validation.
- **D4 (count and exclude from extractive training):** gold spans longer than 384 wordpieces are counted above and excluded from extractive training; reported as a limitation.
- Open: validation support for categories beyond V0 is measured but V1 membership is not decided (PLAN Q4, Q8).
- Open: 4 JSON titles have no PDF with an identical stem (see section 12).

