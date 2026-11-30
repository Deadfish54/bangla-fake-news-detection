# NB15 trained verifier (XLM-R-large cross-encoder), Colab T4, 2 epochs, 18,311 training pairs

- Held-out dev (synthetic edits on VAL stories): AUC 0.937 (numbers 0.928, date 0.976, outcome 0.935, name 0.912); control pairs flagged 20.6%
- Training log: epoch 1 val loss 0.420 / AUC 0.886; epoch 2 val loss 0.296 / AUC 0.953
- AI stress test, 106 stories with evidence, pair score (fabrication above faithful rewrite) by manipulation:
  numbers 81.8%, claim 51.4%, outcome 50.0%  (overall 60.4%)
- Reference on the same 106 stories: Qwen3-8B zero-shot 75.5% (numbers 88%, outcome 78%, claim 62%)
