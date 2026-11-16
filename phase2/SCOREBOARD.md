# Fatoorti Phase 2 Scoreboard

## Training

| Metric | Qwen Base | After CPT | After SFT |
|---|---:|---:|---:|
| Held-out CPT perplexity | 10.729827 | **7.510773** | Not measured |
| SFT validation loss | — | — | **0.137164** |

## 30-question Phase 1 evaluation

These figures are **provisional rubric-based answer reviews**, with 1 point for fully correct, 0.5 for partial, and 0 otherwise. They must not be presented as independently verified human grading or a two-rater study.

| Variant | Full | Partial | Weighted accuracy | Refusal accuracy | Average latency |
|---|---:|---:|---:|---:|---:|
| Qwen Base | 0 | 8 | 13.33% | 0% | 5.172 s |
| Qwen CPT | 6 | 3 | 25.00% | 0% | 6.993 s |
| Qwen CPT+SFT | 7 | 3 | **28.33%** | 0% | 3.444 s |

The refusal subset has three test questions. The underlying raw model responses are saved in `qwen_experiment/results/qwen_*_results.csv`. The original scoring script creates columns for grading; final human grades should be reviewed and recorded separately.

**Assessment:** CPT lowered held-out perplexity and SFT improved task-specific answer quality modestly. However, overall accuracy remained low, and the system failed to learn dependable refusal behavior. This remains an experimental model, not a production-ready bill explainer.
