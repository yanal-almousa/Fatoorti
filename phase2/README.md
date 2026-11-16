# Fatoorti Phase 2 — Qwen2.5-1.5B

This folder contains the Phase 2 experiment on Arabic Jordanian electricity-bill explanations. It preserves the repository's Phase 1 project unchanged.

## Method

- Base model: `Qwen/Qwen2.5-1.5B` (**base model**, not Instruct).
- Continued pretraining (CPT): 24 text documents (10 anonymized bills and 14 tariff pages); 21 for training, 3 held out; 3 epochs.
- Supervised fine-tuning (SFT): 300 synthetic Arabic tariff QA pairs, separated into 270 training and 30 validation pairs; 3 epochs.
- Quantization: 4-bit NF4; LoRA rank 8, alpha 16, dropout 0.05.
- Random seed: 42.
- Evaluation: 30 Phase 1 questions tested on base, CPT, and CPT+SFT variants.

## Repository files

- `qwen_experiment/train_qwen_cpt.py` — train CPT and produce held-out perplexity/loss
- `qwen_experiment/train_qwen_sft.py` — continue SFT from CPT LoRA adapter
- `qwen_experiment/score_qwen.py` — evaluate base, CPT, SFT on the same Phase 1 set
- `qwen_experiment/config.yaml` — model/training parameters
- `data/cpt/` and `data/sft/` — training corpus, split, SFT pairs
- `data/bills.csv` and `tests/test_questions.csv` — anonymized bill records and 30 questions
- `qwen_experiment/results/` — training histories, three model-generation CSVs, before/after examples and plots
- `SCOREBOARD.md` — comparison and known limitations

## Run in Google Colab

The **original training scripts are preserved as used**, including their Google Drive path. Set GPU runtime (T4) and mount Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

The scripts expect the contents of this `phase2/` folder under
`/content/drive/MyDrive/Fatoorti_Phase2`, e.g. `/content/drive/MyDrive/Fatoorti_Phase2/qwen_experiment/config.yaml`.

Install dependencies with `pip install -r requirements.txt` (versions should be pinned to the actual experimental environment if strict bitwise reproduction is required).

Then run in order:

```bash
python /content/drive/MyDrive/Fatoorti_Phase2/qwen_experiment/train_qwen_cpt.py
python /content/drive/MyDrive/Fatoorti_Phase2/qwen_experiment/train_qwen_sft.py
python /content/drive/MyDrive/Fatoorti_Phase2/qwen_experiment/score_qwen.py
```

**Checkpoints are deliberately excluded** from GitHub. To run evaluation without training, copy the existing adapters from the original Drive experiment into:
`qwen_experiment/checkpoints/cpt/best` and
`qwen_experiment/checkpoints/sft/best`.
The scripts require a CUDA GPU. This repository contains recorded results; model training has not been rerun during the GitHub upload.

## Results and limitations

CPT held-out perplexity decreased from **10.7298** to **7.5108**. SFT final validation loss was **0.1372**. See `SCOREBOARD.md` and the raw response CSVs for the 30-question comparison.

Rubric-based question scores were a preliminary review, not a blinded two-person evaluation. SFT examples were generated from tariff formulas rather than independently collected questions. The held-out tariff page comes from the same multi-page guide as training pages, so that metric can overestimate generalization to entirely unseen documents. Refusals were not learned reliably. Do not rely on this language model alone for actual bill calculations without a deterministic calculator and verification.

## Privacy

Only anonymized bill text and numeric records are included. Unredacted bill images, identities, account numbers, credentials, and model checkpoints are not included. The tariff text derives from the EMRC guide; consult the authoritative tariff guide for current rules.
