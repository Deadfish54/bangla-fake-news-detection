# Confound check: do the fabrications differ from their twins in more than the changed fact?

Word novelty = share of an article's distinct words that do not occur in a reference text.

- Against the original article (median): fabrication 0.42, faithful rewrite 0.21. The fabrication has more new words than its rewrite in 150/150 stories.
- A word-novelty rule against the retrieved evidence ranks the fabrication above its rewrite in 96.2% of the 106 evidence stories (AUC 0.752), more than any model.
  So the pair score on this stress test can be won by "how much was rewritten", not only by truth.
- Qwen3-8B + evidence (real NB12 scores) is NOT explained by this: its pair score is highest where the novelty gap is smallest
  (87.1% / 72.9% / 72.2% over the three thirds of the gap, n = 35/35/36), and its score difference is uncorrelated with the gap (r = -0.10).
- Next step: a minimal-edit version of the stress test (fabrication = faithful rewrite with only the stated facts changed), so that pair scores measure facts only.
