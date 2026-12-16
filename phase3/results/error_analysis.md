# Phase 3 error analysis

Scores come from the `score_final` / `score` columns of the answer files (1 correct, 0.5 partly correct, 0 wrong),
graded by the team in one joint pass with the error cause for every answer below 1. All models: the same 30 test
questions, the same prompt (training system prompt + tariff rules + bill fields), greedy decoding, 256 new tokens.

## Failure causes

| Cause | LoRA (best fine-tuned) | QLoRA | Unsloth | Laptop GGUF |
|---|---:|---:|---:|---:|
| memorization | 7 | 17 | 10 | 11 |
| missing knowledge | 10 | 5 | 10 | 9 |
| refusal error | 3 | 4 | 4 | 2 |
| format | 1 | 0 | 0 | 2 |
| forgetting | 1 | 0 | 0 | 0 |
| **answers below 1** | **22** | **26** | **24** | **24** |

**Memorization** is the main failure of the fine-tuned models. All 270 training answers are short tariff sums such as
"بند الطاقة يساوي 66.200 دينار" or "الشريحة الثانية وسعرها 0.100 دينار", so the models answer almost everything with that
pattern, even questions about kWh, meter readings or yes/no. Example, Q2 "كم كيلوواط انحسب علي هالشهر؟" (expected 213 kWh):
QLoRA "الناتج 21.300 دينار.", Unsloth "الناتج 213.000 دينار.".

**Refusal errors:** the training data has no refusal examples, so LoRA and QLoRA answer all three out-of-scope questions
(refusal accuracy 0%). Example, Q30 "كيف بركب طاقة شمسية على السطح؟": LoRA "الشريحة الثانية 0.120 دينار.".
Base 3-shot refuses two of the three.

**Missing knowledge:** the fact is in the bill fields or rules in the prompt, but the answer is wrong.
Example, Q13 (expected 0.120 JD, unsubsidized): every fine-tuned model says 0.200.

**Forgetting:** Q13 is answered correctly by the zero-shot base model and wrongly by LoRA.

**Format:** Q6, LoRA switches to Chinese in the middle of the answer ("نعم،你是被覆盖的…").

## LoRA vs QLoRA

Only 1 of 30 answers is identical. The scores differ on 11 questions:

| Q | LoRA | QLoRA | What happened |
|---|---:|---:|---|
| 2 | 1 | 0 | QLoRA gives money (21.300 دينار) instead of 213 kWh |
| 5 | 1 | 0 | QLoRA gives a tier price instead of "yes" |
| 7 | 1 | 0 | QLoRA says 2.500 instead of 2.000 |
| 8 | 1 | 0 | QLoRA says 0.000 instead of 1.000 |
| 10 | 0 | 1 | QLoRA reads the meter correctly, LoRA gives 51 and 200 |
| 11 | 0.5 | 0 | QLoRA says 3.333 instead of 0.333 |
| 12 | 1 | 0.5 | QLoRA calls the meter fee a tier |
| 15 | 0.5 | 0 | QLoRA only repeats 13.750 |
| 19 | 0.5 | 0 | QLoRA gives 0.000 |
| 20 | 0.5 | 0 | QLoRA gives a tier template |
| 26 | 0.5 | 0 | QLoRA gives 0.000 |

QLoRA is wrong more often (15% vs 35%) and leans harder on the training template (17 memorization failures vs 7),
even though its validation loss was lower (0.1445 vs 0.1497). The validation set has the same template as the training set,
so a low validation loss rewards copying the template and does not predict test accuracy.

## 16-bit LoRA vs laptop GGUF (Q4_K_M)

Only 4 of 30 answers are identical. The scores differ on 7 questions:

| Q | LoRA 16-bit | GGUF | What happened |
|---|---:|---:|---|
| 2 | 1 | 0 | GGUF: "الشريحة الثالثة وسعرها 213 دينار" |
| 5 | 1 | 0 | GGUF gives a tier price instead of "yes" |
| 10 | 0 | 1 | GGUF reads the meter correctly |
| 12 | 1 | 0.5 | GGUF calls the meter fee a tier |
| 15 | 0.5 | 0 | GGUF says 0.200 per kWh |
| 20 | 0.5 | 0 | GGUF lists only two tiers |
| 26 | 0.5 | 0 | GGUF gives a tier price list |

Accuracy fell from 35.00% to 25.00% after 4-bit quantization. The merge itself changed nothing (adapter and merged
model gave identical answers on 5/5 questions, `results/merged/adapter_vs_merged.csv`), so the change comes from
quantization (and llama.cpp numerics). GGUF also repeats itself once (Q29, cut off at 256 tokens).

### Template and thinking mode

Ollama 0.40 ignored the `TEMPLATE` in our Modelfile and used the Qwen3 Jinja template stored inside the GGUF file
(`ollama show fatoorti --template`). That template turns thinking on unless it is told otherwise, so the first local
answers started with an invented `<think>` block. Calling the model with `think=False` (as `app/app.py` already does and
`score_ollama.py` now does) fixed it. The earlier local score of 5% was most likely measured with thinking on.

## Extra experiment: LoRA on SFT v2

The v1 failures point at the training data, so we added 100 pairs (`phase3/make_sft_v2.py`): 40 refusals on unrelated topics
and 60 questions that make the model read fields from an invented bill in the prompt (company, city, month, reading date,
fuel difference, settlement). None of them copies or paraphrases a test question (highest character-trigram similarity
0.29, `phase3/data/sft_v2/overlap_check.csv`), and the refusal topics avoid the three test refusals. Same LoRA settings.

| | LoRA v1 | LoRA v2 |
|---|---:|---:|
| Accuracy | 35.00% | 38.33% |
| Refusal accuracy | 0% | **100%** |
| Memorization failures | 7 | 2 |
| Refusal errors | 3 | 5 |

What changed, question by question: v2 now refuses all three out-of-scope questions (Q28–Q30) and answers Q4 (18.300) and
Q10 (meter readings) correctly. But it learned to refuse too eagerly: it refused five answerable questions (Q6, Q13, Q14,
Q15, Q25), all of them about prices or tariff rules, and it got Q5 and Q7 wrong that v1 had right. The "الناتج ... دينار"
template mostly disappeared (memorization 7 → 2), and one new template appeared: Q12 says the meter is "in Aqaba", copied
from the invented bills. The gain is about 1 question in 30, which is within the noise of a 30-question test set; the
refusal change (0/3 → 3/3) is the clear effect.
