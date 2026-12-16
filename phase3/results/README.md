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
