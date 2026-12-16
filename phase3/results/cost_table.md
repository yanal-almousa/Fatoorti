# Phase 3 training cost

All runs: Qwen3-1.7B, the 270 Phase 2 SFT pairs (30 for validation), LoRA r=16, alpha=32, dropout 0.05,
all linear layers, learning rate 2e-4, 3 epochs, batch 1 with gradient accumulation 16 (effective batch 16),
5 warmup steps (about 10%), cosine schedule, FP16, gradient checkpointing, seed 42, loss on the answer only.
Every run took 51 optimizer steps on a Colab Tesla T4 (15 GB).

| Run | Base model in memory | Trainable parameters | Memory estimate | Peak GPU memory (measured) | Training time | Adapter size | Best validation loss |
|---|---|---:|---:|---:|---:|---:|---:|
| LoRA | 16-bit | 17,432,576 (1.003%) | about 3.6 GB | 3.73 GB | 8.94 min | 66.55 MB | 0.1497 |
| QLoRA, first run | 4-bit NF4 | 17,432,576 (1.003%) | about 2.4 GB | 3.02 GB | 9.63 min | 66.55 MB | 0.1580 |
| QLoRA, rerun (used for scoring) | 4-bit NF4 | 17,432,576 (1.003%) | about 2.4 GB | 3.02 GB | 10.19 min | 66.55 MB | 0.1445 |
| Unsloth QLoRA | 4-bit | 17,432,576 (1.003%) | about 2.4 GB | 4.39 GB | 4.34 min | 66.55 MB | 0.1407 |
| LoRA on SFT v2 (extra experiment) | 16-bit | 17,432,576 (1.003%) | about 3.7 GB | 4.31 GB | 9.89 min (69 steps) | 66.55 MB | 0.1397 |

Peak memory is `torch.cuda.max_memory_allocated()` after training, in GiB. Sources: `phase_3.ipynb` (LoRA, first QLoRA run, Unsloth),
`results/qlora_rerun/metrics.json` (QLoRA rerun), `results/*/metrics_from_drive.json` (steps, validation loss, adapter size).

## How the memory estimates were made

Qwen3-1.7B has 1,720,574,976 base parameters; 311,164,928 of them are the token embedding (151,936 × 2,048, shared with the output layer).
The adapter has 17,432,576 trainable parameters.

**LoRA (16-bit base):**
- base weights: 1.72 B × 2 bytes = 3.20 GiB
- adapter weights, gradients and Adam states in fp32: 17.4 M × 16 bytes = 0.26 GiB
- activations: short sequences (at most 139 tokens), batch 1, gradient checkpointing: about 0.1–0.2 GiB
- **estimate about 3.6 GiB, measured 3.73 GiB**

**QLoRA (4-bit base):**
- the textbook estimate (every weight in 4 bits, 1.72 B × 0.5 bytes = 0.80 GiB, plus the same 0.26 GiB adapter) gives about 1.2 GiB
- but bitsandbytes does not quantize the embedding (18% of the model), and `prepare_model_for_kbit_training` casts the
  non-quantized weights to fp32: 0.31 B × 4 bytes = 1.16 GiB for the embedding alone
- quantized linear layers 1.41 B × 0.5 bytes = 0.66 GiB, plus quantization constants about 0.08 GiB
- that gives about 1.9 GiB for the base, which matches the 1.96 GiB measured before training
- adding the adapter (0.26 GiB) and fp32 activations and logits: **estimate about 2.4 GiB, measured 3.02 GiB**

## LoRA vs QLoRA

- QLoRA used 0.71 GiB (19%) less peak memory than LoRA, far less than the 4× saving the weight size alone suggests,
  because the embedding stays unquantized and in fp32.
- QLoRA was slower (9.63 and 10.19 min vs 8.94 min) because the 4-bit weights are dequantized in every forward and backward pass.

## Unsloth vs QLoRA

- Unsloth was about 2.2× faster (4.34 min vs 9.63 min) on the same 51 steps.
- It used more peak memory in this setup (4.39 GiB vs 3.02 GiB).
- The Unsloth run used TRL's `SFTTrainer` with Unsloth's padding-free batching and `train_on_responses_only`, so its loss also
  covered the empty `<think></think>` block (23 supervised tokens on the first example instead of 20). Model, data, rank,
  learning rate, batch size and number of steps were the same.

## LoRA on SFT v2

360 training pairs instead of 270, so 69 optimizer steps instead of 51. Its peak memory is higher (4.31 GB vs 3.73 GB)
because the 60 bill-reading pairs carry the bill fields in the prompt, so sequences are several times longer.
