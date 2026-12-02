# NB16: sentence-level decompose-then-verify, Qwen3-8B (4-bit), hybrid evidence top-3
Run by Arpita Majumder on Kaggle (5.0 h; 4,786 AI sentences took 215 min). Dev step skipped (time limit), so no dev thresholds.
103 evidence stories (3 fewer than NB12 because the hybrid search also excludes dense near-copies).

| Score (103 stories) | Pair fake>rewrite | AUC | By type (claim / numbers / outcome) | Novelty gap small/mid/large |
|---|---|---|---|---|
| article (top-2 hybrid evidence) | 72.3 | 0.658 | 53 / 94 / 74 | 90 / 59 / 68 |
| sent_max | 62.6 | 0.636 | 42 / 95 / 56 | 71 / 63 / 53 |
| sent_top2 | 65.5 | 0.636 | 41 / 97 / 64 | 71 / 56 / 69 |
| combo (article + sent_top2) | 72.8 | 0.672 | 49 / 97 / 77 | 83 / 65 / 71 |

Finding: checking sentence by sentence is near-perfect for changed numbers (95-97%) but worse for claims and outcomes,
because added false claims have no matching evidence sentence. With Qwen3-8B it does not beat whole-article checking (NB12, 75.5%).
