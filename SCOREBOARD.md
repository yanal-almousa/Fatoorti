# Fatoorti — Evaluation Scoreboard

The following scores are the reported results from the project's experiments. They should be interpreted in the context of each experiment's evaluation setup.

| Stage / Model | Reported score | Notes |
|---|---:|---|
| Phase 2 Base | 13.33% | Previously reported result |
| Phase 2 CPT | 25.00% | Previously reported result |
| Phase 2 CPT + SFT | 28.33% | Previously reported result |
| Qwen3-1.7B zero-shot | 58.33% | Phase 3 baseline |
| Qwen3-1.7B 3-shot | 58.33% | Phase 3 baseline |
| LoRA16 | 36.67% | Fine-tuned model |
| QLoRA | 30.00% | Fine-tuned model |
| Unsloth QLoRA | 26.67%* | Provisional result |
| Local GGUF Q4_K_M | 5.00%** | Local Ollama evaluation |

* The Unsloth result is provisional because the evaluation output was inconsistently truncated across test questions. It should not be treated as a fully reliable comparison until it is re-evaluated under identical settings.

** The local GGUF result corresponds to a weighted score of 1.5/30 on the 30-question test set. It was graded by one grader; inter-grader agreement was not measured.

## Evaluation Notes

- These results come from different stages and evaluation runs. They should not automatically be treated as a perfectly controlled, like-for-like comparison.
- Do not interpret score differences as being caused by quantization alone. Model conversion, prompt/template formatting, and inference settings may also affect the result.
- Phase 2 scores are preserved as previously reported and have not been re-scored here.
- The Phase 3 rows have no output files in the repository yet. They count as unverified until the runs' CSVs are added under `phase3/results/` (see `phase3/results/README.md`).
