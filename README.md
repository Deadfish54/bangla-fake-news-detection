# Half of the Fake News Is Not Fake: Auditing BanFakeNews-2.0

**CSE 436 project** · **Authors:** Mahbubul Alam · Joy Das · Arpita Majumder · **Supervisor:** Antu Chowdhury
East Delta University, Department of Computer Science & Engineering

BanFakeNews-2.0 is the largest Bangla fake news dataset, and models trained on it report up to 89 macro-F1.
We opened its "fake" class to check what is inside, and whether models learn to detect fake news or only shortcuts.

## Team

| Member | GitHub |
|---|---|
| Mahbubul Alam | [@Deadfish54](https://github.com/Deadfish54) |
| Joy Das | [@jrjoy10](https://github.com/jrjoy10) |
| Arpita Majumder | [@arpita1-1](https://github.com/arpita1-1) |

Supervisor: Antu Chowdhury

**Paper:** [`paper_audit/main.pdf`](paper_audit/main.pdf) (LaTeX source in [`paper_audit/`](paper_audit/))

**Presentation:** [`presentation/BFN2_Audit_Presentation.pptx`](presentation/BFN2_Audit_Presentation.pptx) (PDF: [`presentation/BFN2_Audit_Presentation.pdf`](presentation/BFN2_Audit_Presentation.pdf))

## Research questions

1. **RQ1** What does the "fake" class really contain?
2. **RQ2** Do models learn fake news, or website clues?
3. **RQ3** Can cutting the shortcut and fine-grained type labels help?

## Main findings

| Finding | Result |
|---|---|
| Data audit | 1,795 texts carry both labels; 700 validation and 681 test articles also appear in training; 460 of 1,000 external-set fakes are fact-checks |
| What the fake class contains (300 labelled articles, weighted) | **52% not fake** (mostly genuine news), **37% satire**, **11% deceptive fake news** |
| Label checks | 91.7% agreement on re-labelling (κ = 0.87); 39 of 40 labels confirmed by outside sources |
| BanglaBERT, fake vs. real | **88.9** macro-F1 on the original split (81 reported before); 89.5 trained on cleaned data |
| Shortcut probes | First + last 60 characters alone: 80.7 macro-F1, full text: 82.3 (TF-IDF) |
| Swap test | Fake-article edges flip 38–46% of real articles to "fake"; control edges 1–2% |
| Edge removal (5 seeds, up to 20 epochs) | Swap flips 32% → 8%, macro-F1 89.4 → 88.9 |
| Training length | Validation peaks at epoch 5; longer training does not help |
| Type classifier (5-fold CV) | 3 types: macro-F1 0.76, 86.3% accuracy (deceptive fakes hardest, F1 0.48); 7 categories: 75.3% accuracy (78.3% with borrowed data) |
| Zero-shot LLM (Qwen2.5-7B) | 64.7 macro-F1; does not use the shortcut (11.0% vs. 11.3% swap flips) |

## Where everything is

| Path | Contents |
|---|---|
| [`paper_audit/`](paper_audit/) | Paper (`main.tex`, `main.pdf`, `refs.bib`) and all figures |
| [`bfn2_llm_fabrication/notebooks/BFN2_00_data_cleaning.ipynb`](bfn2_llm_fabrication/notebooks/BFN2_00_data_cleaning.ipynb) | Data loading and cleaning |
| [`bfn2_llm_fabrication/notebooks/BFN2_20_clean_finetune.ipynb`](bfn2_llm_fabrication/notebooks/BFN2_20_clean_finetune.ipynb) | Audit and clean splits, TF-IDF shortcut probes, BanglaBERT (3 seeds), swap tests, 3-type classifier, zero-shot Qwen2.5-7B |
| [`bfn2_llm_fabrication/notebooks/BFN2_21_fine_types.ipynb`](bfn2_llm_fabrication/notebooks/BFN2_21_fine_types.ipynb) | 7-category type classifier, with borrowed data (BanFakeNews-2020, BanglaBait) |
| [`bfn2_llm_fabrication/notebooks/bfn2_22/`](bfn2_llm_fabrication/notebooks/bfn2_22/) | Edge removal and longer training: 3 inputs × 5 seeds, up to 20 epochs, plus a 20-epoch curve (Kaggle, PC and Mac versions) |
| [`bfn2_llm_fabrication/labeling/`](bfn2_llm_fabrication/labeling/) | Annotation guide and our 300 type labels (by article key, no text) |
| [`results/`](results/) | Result tables (CSV) behind every number in the paper |

`bfn2_22/` is the final edge-removal run. `bfn2_23/` (type classifier with early stopping) was prepared but did not run: Kaggle could not attach the borrowed datasets in a scheduled run, so the paper reports the fixed-epoch type classifier.

## Reproducing

All notebooks ran on Kaggle (GPU T4 x2) or a local GPU. Attach BanFakeNews-2.0 as a Kaggle dataset, then run `BFN2_20`, `BFN2_21` and the `bfn2_22` notebooks in order. BanglaBERT settings: max 256 tokens, AdamW, learning rate 2e-5, batch 16, 10% warm-up, class weights, decision threshold chosen on validation.

**Data policy:** this repository holds no article text. The cleaned splits and any generated articles are kept out on purpose (see `.gitignore`); our labels are stored by article key only. No tokens or API keys are stored here: notebooks read them from Kaggle secrets.

---

# Earlier studies in this repository

## Zero-Shot vs. Fine-Tuned: Bangla Fake News Detection

A cross-dataset study comparing a classical baseline, a fine-tuned Bangla transformer, and open instruction-tuned LLMs (zero-shot and few-shot) for detecting fake news in Bangla.

**Authors:** Mahbubul Alam · Joy Das · Arpita Majumder
**Supervisor:** Antu Chowdhury
East Delta University, Department of Computer Science & Engineering

## Models compared

| Approach | Model |
|---|---|
| Classical baseline | TF-IDF + linear SVM |
| Fine-tuned transformer | BanglaBERT (`csebuetnlp/banglabert`), 3 seeds |
| Open LLMs, zero-shot and 4-shot prompting | Llama-3.1-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct |

Models are trained (where applicable) on **BanFakeNews-2.0** and evaluated both in-distribution and on **BanglaFakeNews2025**, to measure how well each approach transfers to newer, unseen news.

## Key results (macro-F1, %)

| Model | Setting | BFN-2.0 test | BFN-2025 (cross-dataset) |
|---|---|---|---|
| BanglaBERT | fine-tuned | **92.4 ± 0.3** | 79.4 ± 1.6 |
| TF-IDF + SVM | supervised | 88.2 | **83.2** |

On the shared LLM evaluation subsets:

| Model | Setting | BFN-2.0 subset | BFN-2025 subset |
|---|---|---|---|
| BanglaBERT | fine-tuned | **91.0 ± 0.1** | 80.1 ± 1.5 |
| TF-IDF + SVM | supervised | 86.4 | 84.3 |
| Gemma-2-9B-it | zero-shot | 75.1 | **89.4** |
| Llama-3.1-8B-Instruct | 4-shot | 72.8 ± 1.6 | 86.9 ± 1.7 |
| Qwen2.5-7B-Instruct | 4-shot | 65.3 ± 4.4 | 84.8 ± 0.6 |

**Takeaway:** fine-tuned BanglaBERT is strongest in-distribution but drops about 13 points on newer news, while prompted LLMs generalise better across datasets. Full tables, cross-dataset drop and error analysis are in `04_results.ipynb`.

## Notebooks

| Notebook | Contents |
|---|---|
| `01_data_and_svm_baseline.ipynb` | Data loading, cleaning, splits, TF-IDF + SVM baseline |
| `02_banglabert_finetuning.ipynb` | BanglaBERT fine-tuning over 3 seeds |
| `03_llm_prompting_{llama,gemma,qwen}.ipynb` | Zero-shot and few-shot prompting per LLM |
| `04_results.ipynb` | Results tables, cross-dataset drop, error analysis |

## Running

All notebooks were run on Kaggle (GPU). Attach the BanFakeNews-2.0 and BanglaFakeNews2025 datasets, and add a Hugging Face token as a Kaggle secret for the gated LLMs (Llama, Gemma). No tokens are stored in this repo.

---

## New study (Nov 2026): LLM-fabricated Bangla news

Work on BanFakeNews-2.0 only, testing whether detectors can catch fake news written by an LLM, is in
[`bfn2_llm_fabrication/`](bfn2_llm_fabrication/). It contains notebooks (Kaggle and Colab), results and the paper source.
