# Fatoorti – Phase 3

Fatoorti is an Arabic assistant for explaining Jordanian residential electricity bills.
Phase 3 fine-tunes a small instruction model (Qwen3-1.7B) with LoRA, QLoRA and Unsloth QLoRA,
merges the best adapter, converts it to GGUF Q4_K_M and runs it locally with Ollama.

**Design rule:** the LLM explains, Python calculates. Tariff and bill amounts come from
`app/calculator.py`, never from the model's own arithmetic.

## Folder layout

```text
phase3/
├── config.yaml            all settings (model, data paths, training, LoRA, QLoRA, Unsloth, Hub repos)
├── requirements.txt
├── src/
│   ├── data_prep.py       loading data and building the same prompt for every model
│   └── train_utils.py     padding, loss history and plots
├── eval_baseline.py       zero-shot and 3-shot evaluation of the base model
├── train_lora.py          LoRA (16-bit base) and QLoRA (4-bit base) training
├── train_unsloth.py       QLoRA with Unsloth
├── score_hf.py            answers the 30 test questions with any adapter or merged model
├── merge_and_convert.py   merge, adapter-vs-merged check, GGUF conversion, Q4_K_M, upload
├── score_ollama.py        answers the 30 test questions with the local Ollama model, records tokens/s
├── summarize_scores.py    accuracy, refusal accuracy and grader agreement from graded CSVs
├── results/               outputs of real runs only (see results/README.md)
└── app/                   the local application (app.py, calculator.py, bill_lookup.py, Modelfile)
```

## Data

| What | Path | Size |
|---|---|---|
| Training pairs | `phase2/data/sft/train.jsonl` | 270 |
| Validation pairs | `phase2/data/sft/validation.jsonl` | 30 |
| Held-out test questions | `phase2/tests/test_questions.csv` | 30 (13 easy, 9 medium, 5 hard, 3 refusal) |
| Bill records | `phase2/data/bills.csv` | 10 bills |

`phase2/tests/test_questions.csv` has the same content as `eval/seed_test_set.csv` (Phase 1).
No training or validation question appears in the test set (checked by exact match).

Every model gets the same prompt: the system prompt from `config.yaml`, then the tariff rules and the
fields of the bill named in the test question's `source` column, then the question.
Decoding is greedy with the same `max_new_tokens` for every model.

## Setup

GPU steps (baseline, training, merging) run on Colab or Kaggle with a T4. The app and the local
evaluation run on the laptop.

```bash
git clone https://github.com/yanal-almousa/Fatoorti.git
cd Fatoorti/phase3
pip install -r requirements.txt
huggingface-cli login        # only needed to upload adapters / GGUF
```

## 1. Baseline (zero-shot and 3-shot)

```bash
python eval_baseline.py
```

Writes `results/baseline/baseline_zero_shot.csv` and `results/baseline/baseline_3_shot.csv`.
The 3 examples are drawn from the training pairs with the fixed seed.

## 2. LoRA and QLoRA

```bash
python train_lora.py --mode lora
python train_lora.py --mode qlora
```

Same model, data and settings. QLoRA only changes the base model to 4-bit NF4.
Settings (from `config.yaml`): rank 16, alpha 32, dropout 0.05, all linear layers, learning rate 2e-4,
3 epochs, batch 1 with gradient accumulation 16, 5 warmup steps, cosine schedule, weight decay 0.01,
FP16, gradient checkpointing, max length 512, evaluation and saving every 25 steps,
best checkpoint chosen by validation loss. Loss is computed on the answer tokens only.

Each run writes `results/<mode>/metrics.json` with trainable parameters, optimizer steps, training time,
a memory estimate before training, peak GPU memory, best validation loss and adapter size,
plus `history.csv` and `loss.png`. Add `--push` to upload the adapter to the private Hub repo.

## 3. Unsloth QLoRA

Use a fresh runtime, because Unsloth has to be imported before transformers:

```bash
pip install unsloth
python train_unsloth.py
```

Writes the same files to `results/unsloth/`. If Unsloth fails to install or run, keep the error
message in `results/unsloth/` and report it instead of a number.

## 4. Score the fine-tuned models

```bash
python score_hf.py --name lora    --adapter checkpoints/lora/best
python score_hf.py --name qlora   --adapter checkpoints/qlora/best   --load-in-4bit
python score_hf.py --name unsloth --adapter checkpoints/unsloth/best --load-in-4bit
```

`answers.csv` has a `truncated` column, so answers that hit the token limit are visible.

## 5. Merge and convert to GGUF

```bash
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-quantize -j
pip install -r llama.cpp/requirements.txt
python merge_and_convert.py --adapter checkpoints/lora/best --llama-cpp llama.cpp --push
```

This merges the adapter into the 16-bit base, checks that the merged model answers the first
5 test questions exactly like the adapter model (`results/merged/adapter_vs_merged.csv`),
converts to GGUF, quantizes to Q4_K_M and uploads the file to the private GGUF repo.

## 6. Run locally with Ollama

Install Ollama from https://ollama.com/ and download the GGUF file from the private repo
https://huggingface.co/fatoorti-team/fatoorti-gguf into `phase3/app/` as `fatoorti-Q4_K_M.gguf`.

```powershell
cd phase3\app
ollama create fatoorti -f Modelfile
python app.py
```

Type `exit` to close the app. The Modelfile sets the stop tokens. Ollama 0.40 uses the Qwen3 chat template stored in the
GGUF file (check with `ollama show fatoorti --template`), and that template turns thinking on by default, so always call the
model with thinking off: `ollama run fatoorti --think=false`, or `think=False` in Python (`app.py` and `score_ollama.py` do this).

## 7. Local evaluation and speed

With Ollama running:

```powershell
cd phase3
python score_ollama.py
ollama ps
```

`results/gguf/run_info.json` records the average tokens per second. Our run: 20.59 tokens/s on average,
`ollama ps` showed 1.6 GB and 100% CPU, on an HP Victus (Intel Core i5-13420H, 16 GB RAM, RTX 3050 6 GB).

## 8. Grading and error analysis

Grade every `answers.csv` by hand (two graders, then agree), fill `error_category` for wrong answers,
then:

```bash
python summarize_scores.py
```

See `results/README.md` for the scoring scale and error categories.

## What was actually run, and where

| Step | Where | Output |
|---|---|---|
| Zero-shot and 3-shot | `eval_baseline.py` on Colab T4 | `results/baseline/` |
| LoRA and Unsloth training, first QLoRA run, first evaluation | `notebooks/phase_3_notebook.ipynb` (Colab T4) | adapters on the Hub, `results/original_runs/` |
| QLoRA rerun with full loss logging | the same notebook code with `logging_steps=1` | `results/qlora_rerun/` |
| Loss curves and adapter sizes of the notebook runs | `collect_existing_runs.py` | `results/lora/`, `results/qlora/`, `results/unsloth/` |
| Scoring of LoRA, QLoRA and Unsloth | `score_hf.py` on Colab T4 | `results/*/answers.csv` |
| Merge and GGUF | `merge_and_convert.py` + llama.cpp on Colab | `results/merged/`, `results/gguf/gguf_file.json` |
| Laptop scoring | `score_ollama.py` with Ollama | `results/gguf/` |

`train_lora.py` and `train_unsloth.py` reproduce the same training settings as scripts.

Extra experiment: `python make_sft_v2.py` builds `data/sft_v2/` (Phase 2 pairs + 40 refusal + 60 bill-reading pairs, with an overlap check against the test set). LoRA was retrained on it with the same settings (`results/lora_v2/`).

## Reproducibility notes

- Seed 42 everywhere; every setting lives in `config.yaml`.
- Checkpoints, merged weights and GGUF files are not committed (`phase3/checkpoints/` is git-ignored).
  Adapters and the GGUF file live in the private Hugging Face repos listed in `config.yaml`,
  with read access for the instructor account `a-mustafa`.
- Bill records are anonymized project data and should be read according to their dates and sources.
