# Phase 3 results

This folder holds only files that a real run produced. Nothing here is filled in by hand except the grading columns.

| Folder | Made by | Files |
|---|---|---|
| `baseline/` | `eval_baseline.py` | `baseline_zero_shot.csv`, `baseline_3_shot.csv` |
| `lora/` | `train_lora.py --mode lora`, then `score_hf.py --name lora` | `metrics.json`, `history.csv`, `loss.png`, `answers.csv`, `run_info.json` |
| `qlora/` | `train_lora.py --mode qlora`, then `score_hf.py --name qlora --load-in-4bit` | same as `lora/` |
| `unsloth/` | `train_unsloth.py`, then `score_hf.py --name unsloth --load-in-4bit` | same as `lora/` |
| `merged/` | `merge_and_convert.py` | `adapter_vs_merged.csv`, `answers.csv`, `merge_info.json` |
| `gguf/` | `score_ollama.py` (on the laptop) | `answers.csv`, `run_info.json` (includes tokens per second) |
| `original_runs/` | `collect_existing_runs.py` | the answer CSVs from `phase_3.ipynb`, copied unchanged |

## Grading

Every `answers.csv` has empty columns `score_grader1`, `score_grader2`, `score_final`, `error_category` and `notes`.

- Score each answer 1 (correct), 0.5 (partly correct) or 0 (wrong).
- Two team members grade on their own first, then agree on `score_final`.
- For every wrong or partly correct answer, fill `error_category` with one of:
  `wrong_tariff_tier`, `wrong_fee`, `meter_reading`, `discount`, `wrong_total`, `outdated_info`,
  `repetition_or_incomplete`, `truncated`, `refusal_error`, `test_case_problem`.
- Then run `python summarize_scores.py` to get accuracy, refusal accuracy, grader agreement,
  truncated answers and tokens per second for the scoreboard.

## Status of the numbers in the root SCOREBOARD.md

The Phase 3 numbers in `SCOREBOARD.md` (zero-shot, 3-shot, LoRA, QLoRA, Unsloth, GGUF) were reported
from runs whose output files are not in this repository yet. Until those files (or new runs) are added
here, treat those numbers as unverified.

## Why the first evaluations should be re-run

In `phase_3.ipynb` the models were not all asked the same way:

- Zero-shot: one system prompt with the tariff rules, and the bill fields in the user message.
- 3-shot, LoRA and QLoRA: a different system prompt, and the Phase 2 "سؤال: ... إجابة:" text inside the user message.
- Training: a third system prompt and no bill fields at all.
- Unsloth: no system prompt, and the run stopped at question 17 (input longer than 512 tokens) and was resumed.

So the 58.33% vs 36.67% gap may come partly from the prompt, not only from fine-tuning.
`score_hf.py` asks every model with the training system prompt plus the bill fields and 100 new tokens,
so re-scoring all versions with it gives a fair comparison. Keep the original CSVs in `original_runs/` as history.
