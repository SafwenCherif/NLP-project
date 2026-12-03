# PDF text vs labelled JSON text (measurement)

Script: `scripts/align_pdfs.py`. Extractor: `pdftotext -layout`. Alignment: word level (case and punctuation removed), difflib.

- Contracts with a PDF: 506 of 510; extraction errors: 0; missing: 4
- Identical after whitespace normalisation: 16 (raw identical: 0)
- Share of JSON words found in the PDF text (min / 5% / median / 95% / max): [0.864, 0.977, 1.0, 1.0, 1.0]
- Contracts with rate >= 0.99: 461; >= 0.95: 493; < 0.90: 3
- Gold spans (train / validation only) mapped reliably: train 8422 of 8761, validation 2281 of 2352

## Lowest-aligned contracts

| Title | Split | Pages | Rate (JSON words) | Non-blank chars/page |
|---|---|---:|---:|---:|
| SECURIANFUNDSTRUST_05_01_2012-EX-99.28.H.9-NET INVESTMENT INCOME MAINT | train | 4 | 0.864 | 1995 |
| CURAEGISTECHNOLOGIES,INC_05_26_2010-EX-1-CORPORATE SPONSORSHIP AGREEME | test | 3 | 0.8757 | 3473 |
| INTRICONCORP_03_10_2009-EX-10.22-Strategic Alliance Agreement | train | 25 | 0.883 | 1674 |
| KALLOINC_11_03_2011-EX-10.1-STRATEGIC ALLIANCE AGREEMENT | train | 46 | 0.9083 | 1352 |
| SFGFINANCIALCORP_05_12_2009-EX-10.1-SOFTWARE LICENSE AND MAINTENANCE A | train | 20 | 0.9173 | 2116 |
| ON4COMMUNICATIONSINC_07_02_2009-EX-10.1-PROMOTION AGREEMENT | val | 5 | 0.927 | 2490 |
| GRANTIERRAENERGYINC_05_07_2012-EX-10.6-TRANSPORTATION CONTRACT | test | 106 | 0.9284 | 1768 |
| ReynoldsConsumerProductsInc_20200121_S-1A_EX-10.22_11948918_EX-10.22_S | train | 52 | 0.931 | 1824 |
| WHITESMOKE,INC_11_08_2011-EX-10.26-PROMOTION AND DISTRIBUTION AGREEMEN | train | 40 | 0.9326 | 1424 |
| AURASYSTEMSINC_06_16_2010-EX-10.25-STRATEGIC ALLIANCE AGREEMENT | train | 19 | 0.9369 | 1960 |
| CERES,INC_01_25_2012-EX-10.20-Collaboration Agreement | val | 154 | 0.9383 | 1569 |
| MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT | train | 16 | 0.9472 | 1222 |
| BizzingoInc_20120322_8-K_EX-10.17_7504499_EX-10.17_Endorsement Agreeme | test | 11 | 0.9491 | 1823 |
| SoupmanInc_20150814_8-K_EX-10.1_9230148_EX-10.1_Franchise Agreement2 | train | 2 | 0.9522 | 2248 |
| SANDRIDGEENERGYINC_08_06_2009-EX-10.6-OPERATIONS AND MAINTENANCE AGREE | train | 29 | 0.9531 | 2060 |
