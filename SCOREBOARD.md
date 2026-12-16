# Fatoorti — Scoreboard

All rows use the same 30 test questions (`phase2/tests/test_questions.csv`, 3 of them refusal questions) and greedy decoding.
Scoring: 1 correct, 0.5 partly correct, 0 wrong. Accuracy = points / 30.

## Phases 2 and 3

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---:|---:|---:|---:|
| 2 | Qwen2.5-1.5B, base | No training | 13.33% | 0% | — | — |
| 2 | Qwen2.5-1.5B + continued pretraining | QLoRA adapter (Phase 2) | 25.00% | 0% | not recorded | not recorded |
| 2 | Qwen2.5-1.5B + continued pretraining + SFT | QLoRA adapter (Phase 2) | 28.33% | 0% | not recorded | not recorded |
| 3 | Qwen3-1.7B, zero-shot | No training | 43.33% | 33.33% | — | — |
| 3 | Qwen3-1.7B, 3-shot prompt | No training | **60.00%** | **66.67%** | — | — |
| 3 | Qwen3-1.7B + SFT | LoRA (16-bit base) | 35.00% | 0% | 3.73 GB | 8.94 min |
| 3 | Qwen3-1.7B + SFT | QLoRA (4-bit base) | 15.00% | 0% | 3.02 GB | 10.19 min |
| 3 | Qwen3-1.7B + SFT | QLoRA with Unsloth | 21.67% | 33.33% | 4.39 GB | 4.34 min |
| 3 | Best model (LoRA), Q4_K_M GGUF on a laptop | Local deployment (Ollama) | 25.00% | 0% | — | — |
| 3 (extra) | Qwen3-1.7B + SFT v2 (adds 40 refusal and 60 bill-reading pairs) | LoRA (16-bit base) | 38.33% | **100%** | 4.31 GB | 9.89 min |

Phase 2 rows are copied from `phase2/SCOREBOARD.md` as reported (not re-scored); Phase 2 did not record peak memory or training time.

Phase 3 settings: the training system prompt, the tariff rules and the bill fields named in each question's source,
256 new tokens. Answers and grades: `phase3/results/*/answers.csv` and `phase3/results/baseline/`.
Costs: `phase3/results/cost_table.md`. Failure analysis: `phase3/results/error_analysis.md`.

Laptop: HP Victus, Intel Core i5-13420H, 16 GB RAM, RTX 3050 6 GB (Ollama ran on the CPU: `ollama ps` showed 100% CPU, 1.6 GB).
GGUF file 1.03 GB, speed 20.59 tokens/s on average (median 20.14), 3.76 s per answer.

The extra row is an experiment after the required runs: same LoRA settings, training data v2 from `phase3/make_sft_v2.py`
(the 300 Phase 2 pairs plus 100 new pairs, none overlapping the test set; see `phase3/data/sft_v2/overlap_check.csv`).
It fixed refusals (3/3) but refused 5 answerable questions; details in `phase3/results/error_analysis.md`.

## Earlier Phase 3 numbers

The first Phase 3 evaluation in `phase_3.ipynb` (kept in `phase3/results/original_runs/`) asked the models with different
prompts and 100 new tokens: zero-shot 58.33%, 3-shot 58.33%, LoRA 36.67%, QLoRA 30.00%, Unsloth 26.67% (cut off and resumed),
laptop GGUF 5.00% (thinking mode on). They are not comparable with each other, so the table above replaces them.
