# NB14: Gemma 3 27B (4-bit, Kaggle T4 x2) + hybrid evidence (BGE-M3 + char TF-IDF, top-2 reports)
Run by Arpita Majumder on Kaggle (6.3 h). Same 106 evidence stories as NB12, plus all 150.

| | 106 stories | all 150 |
|---|---|---|
| Pair: AI fake > true AI rewrite | **86.8%** (92/106, 95% CI 79.0-92.0, p = 3e-15) | 83.3% (CI 76.6-88.4) |
| Pair: AI fake > original | 83.0% | 76.7% |
| AUC (fake vs both real) | 0.768 | 0.725 |
| Caught / false alarms at the model's own answer | 32/106 / 14/212 (6.6%) | 39/150 / 18/300 |
| Caught / false alarms at 10% dev FA threshold | 48/106 / 32/212 (15%) | 61/150 / 43/300 |
| Pair by type | numbers 93.9, outcome 86.1, claim 81.1 | |
| Pair by word-novelty gap (small/mid/large) | 91 / 86 / 83 (r = -0.14) | 90 / 80 / 80 |

Reference (NB12, Qwen3-8B, TF-IDF top-1 evidence, 106 stories): 75.5% (CI 66.5-82.7); numbers 88, outcome 78, claim 62.
Number rule with the new evidence: 76.4% pair, but 90/69/71 across novelty terciles (r = -0.31), so it partly follows the confound.
Dev set (Llama-edited train fakes vs real val, 120/120): AUC 0.639 (Gemma), 0.543 (number rule).
