# Detecting LLM-Fabricated Bangla News: Limits of Fine-Tuned Classifiers on BanFakeNews-2.0

**Authors:** Mahbubul Alam · Joy Das · Arpita Majumder — **Supervisor:** Antu Chowdhury
East Delta University, Department of Computer Science & Engineering

## Question

Detectors trained on BanFakeNews-2.0 reach about 90 macro-F1. Can they catch fake news **fabricated by an LLM**?
We built a 450-article stress test: 150 real articles, 150 faithful LLM rewrites and 150 LLM fabrications.
Each fabrication changes the facts of a real story (numbers, a claim or the outcome); 34% change two or more details.

## Main results

| System | Pair score* | AI fakes caught | False alarms |
|---|---|---|---|
| Fine-tuned classifiers (SVM, BanglaBERT, XLM-R, BLOOM, 8B LLM) | ≈50% | 0–2 / 150 | – |
| Better training recipe (NB11) | 45–52% | 0 / 150 | – |
| 4 classes + "not sure" option (NB13) | – | 0 / 150 | – |
| **Qwen3-8B + retrieved evidence, zero-shot (NB12)** | **75.5%** (p < 10⁻⁶) | **36 / 106** | **21 / 212** |
| Qwen3-14B + evidence (NB12, partial run) | 73.1% | 24 / 52 | 15 / 104 |
| **Gemma 3 27B + hybrid evidence (NB14, Kaggle)** | **86.8%** (CI 79.0-92.0) | 48 / 106 | 32 / 212 |
| Sentence-level checking, Qwen3-8B (NB16) | 72.8% (numbers 97%) | – | – |
| Ceiling: the original report given as evidence (NB10) | 98.7% | – | – |
| Trained verifier: XLM-R-large on 18k synthetic article + evidence pairs (NB15, Colab) | 60.4% (numbers 81.8%, claims/outcomes ≈50%) | 45 / 106 | 60 / 212 |
| Word-novelty rule (not a real detector, see `results/confound_check_word_novelty.md`) | 96.2% | – | – |

\*Pair score is how often the fabrication is ranked above its faithful twin; 50% is chance.

**Takeaway:** classifiers trained on articles alone learn writing style, not facts, so more training cannot fix the problem.
Checking the article against another report of the same event can. A verifier *trained* on simple synthetic edits learns numbers well but not claims or outcomes, and the stress test has a word-novelty confound (see `results/`), so a minimal-edit stress test is the next step.

## Notebooks

| Notebook | Contents | Open |
|---|---|---|
| `BFN2_00` | Data cleaning, story groups, the AI stress test | Kaggle |
| `BFN2_01`–`06` | SVM, SagorBERT, BLOOM-560M, BanglaBERT-large, XLM-R-large, 8B LLM (QLoRA) | Kaggle |
| `BFN2_07` | Training with LLM-edited fakes | Kaggle |
| `BFN2_08` | Results tables | Kaggle |
| `BFN2_12` | Evidence verifier v2 (Qwen3-8B / 14B), T4 x2 | Kaggle |
| `BFN2_13` | 4 classes + "not sure" (selective prediction), CPU | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deadfish54/bangla-fake-news-detection/blob/main/bfn2_llm_fabrication/notebooks/BFN2_13_finegrained_notsure.ipynb) |
| `BFN2_14` | Stronger verifier: hybrid BGE-M3 retrieval + Gemma 3 (27B on Kaggle T4 x2, 12B on one Colab T4), optional Gemini | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deadfish54/bangla-fake-news-detection/blob/main/bfn2_llm_fabrication/notebooks/BFN2_14_stronger_verifier.ipynb) |
| `BFN2_15` | **Trained Bangla verifier** (XLM-R-large cross-encoder on article + evidence pairs) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deadfish54/bangla-fake-news-detection/blob/main/bfn2_llm_fabrication/notebooks/BFN2_15_trained_verifier.ipynb) |
| `BFN2_16` | **Decompose-then-verify**: every sentence checked against its closest evidence sentences (HiSS / FActScore style) + hybrid BGE-M3 retrieval, Qwen3-8B | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deadfish54/bangla-fake-news-detection/blob/main/bfn2_llm_fabrication/notebooks/BFN2_16_decompose_verify.ipynb) |

Notebooks 10 and 11 are still on Kaggle and will be added here.

## Running on Colab

1. Click a Colab badge, then choose **Runtime → Change runtime type → T4 GPU**.
2. Give the notebook the data, in one of two ways:
   - **Kaggle key (recommended):** in Colab, open **Secrets** (the key icon) and add `KAGGLE_API_TOKEN` (Kaggle → Settings → API → Generate New Token), or the older pair `KAGGLE_USERNAME` + `KAGGLE_KEY`. The notebook downloads the cleaned data from our private Kaggle notebook outputs.
   - **Google Drive:** put `train.csv`, `val.csv`, `test.csv`, `ai_test.csv` (and `ai_edited_fakes.csv`) in `MyDrive/BFN2_data/`.
3. Run all. Results are copied to `MyDrive/BFN2_results/`.

## Data and privacy

The cleaned splits and the AI-fabricated test articles are **not** in this repository (see `.gitignore`), so the fabricated articles cannot spread as real news.
`results/` holds scores and metrics only, without article text.
The source dataset is BanFakeNews-2.0 (Shibu et al., 2025; Kaggle `hrithikmajumdar/bangla-fake-news`).

## Paper

`paper/` holds the LaTeX source (IEEE conference template, Overleaf).
