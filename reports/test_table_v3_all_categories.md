# v3 test results, all eight categories (102 test contracts)

Frozen config `configs/final_config_v3.json`. Two test reads, both labelled: the five new categories (first and only run for them, `reports/test_results_v3_new_categories.json`) and the three original categories (second test read for them, authorised by the student, `reports/test_results_v3_original_categories.json`). No setting was changed between the runs.

| Category | Presence P | Presence R | Presence F1 | Span F1 | Substring OK |
|---|---:|---:|---:|---:|---:|
| Governing Law | 0.988 | 0.988 | 0.988 | 0.9486 | 1.0 |
| Expiration Date | 0.939 | 0.9872 | 0.9625 | 0.8851 | 1.0 |
| Anti-Assignment | 0.9595 | 0.9861 | 0.9726 | 0.7257 | 1.0 |
| Cap On Liability | 0.8269 | 0.9773 | 0.8958 | 0.6957 | 1.0 |
| Termination For Convenience | 0.6842 | 0.8966 | 0.7761 | 0.6667 | 1.0 |
| Renewal Term | 0.75 | 0.9231 | 0.8276 | 0.7302 | 1.0 |
| Audit Rights | 1.0 | 0.8421 | 0.9143 | 0.6235 | 1.0 |
| License Grant | 0.9375 | 0.9 | 0.9184 | 0.6479 | 1.0 |

**Macro over the 8 categories (Full system): presence F1 0.907, span F1 0.740.**
Macro of the rule baseline B1 over the same 8: presence 0.760, span 0.440.

| Group | Presence macro F1 [95% CI] | Span macro F1 [95% CI] |
|---|---|---|
| Original three, v3 model | 0.9744 [0.9582, 0.9883] | 0.8531 [0.8216, 0.8841] |
| Original three, v2 model (earlier run) | 0.9744 [0.9566, 0.9895] | 0.8343 [0.8045, 0.868] |
| New five, v3 model | 0.8664 [0.8261, 0.9052] | 0.6728 [0.6267, 0.7176] |

Reading: the joint model did not hurt the original three categories on test (presence the same, span slightly higher than v2, inside the intervals). The new five categories remain clearly weaker than the original three (see `reports/gate_v3_validation_report.md` for the discussion of the validation-to-test gap).
