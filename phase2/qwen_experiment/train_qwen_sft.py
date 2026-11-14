import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import yaml

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import (
    PeftModel,
    prepare_model_for_kbit_training
)

ROOT = Path("/content/drive/MyDrive/Fatoorti_Phase2")
QDIR = ROOT / "qwen_experiment"
DATA = ROOT / "data/sft"
CPT = QDIR / "checkpoints/cpt/best"
OUTPUT = QDIR / "checkpoints/sft"
RESULTS = QDIR / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

with open(QDIR / "config.yaml") as f:
    config = yaml.safe_load(f)

cfg = config["sft"]
seed = config["seed"]

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

assert torch.cuda.is_available(), "Enable T4 GPU."
assert (CPT / "adapter_config.json").exists(), \
    "CPT adapter not found."

# ----------------------------------------
# 1. Load Qwen and the trained CPT adapter
# ----------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    config["model_name"]
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    config["model_name"],
    quantization_config=quantization,
    device_map={"": 0},
    dtype=torch.float16
)

base_model = prepare_model_for_kbit_training(
    base_model,
    use_gradient_checkpointing=True
)

model = PeftModel.from_pretrained(
    base_model,
    str(CPT),
    is_trainable=True
)

model.config.use_cache = False
model.print_trainable_parameters()

print("Qwen CPT adapter loaded for SFT!")

# ----------------------------------------
# 2. Load datasets
# ----------------------------------------

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

train_examples = load_jsonl(DATA / "train.jsonl")
val_examples = load_jsonl(DATA / "validation.jsonl")

print("Training pairs:", len(train_examples))
print("Validation pairs:", len(val_examples))

# ----------------------------------------
# 3. Answer-only loss dataset
# ----------------------------------------

class SFTDataset(Dataset):
    def __init__(self, examples):
        self.samples = []

        for example in examples:
            question = str(example["question"])
            answer = str(example["answer"])

            # Same template will be used at inference.
            prompt = (
                "سؤال: " + question + "\n"
                "إجابة: "
            )

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False
            )["input_ids"]

            answer_ids = tokenizer(
                answer,
                add_special_tokens=False
            )["input_ids"]

            answer_ids.append(tokenizer.eos_token_id)

            ids = prompt_ids + answer_ids

            if len(ids) > cfg["max_length"]:
                raise ValueError(
                    "Example exceeds 512 tokens"
                )

            labels = (
                [-100] * len(prompt_ids)
                + answer_ids
            )

            assert any(x != -100 for x in labels)

            self.samples.append((ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate(batch):
    max_len = max(len(ids) for ids, _ in batch)

    input_ids = torch.full(
        (len(batch), max_len),
        tokenizer.pad_token_id,
        dtype=torch.long
    )
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)

    for i, (ids, lab) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lab)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


train_data = SFTDataset(train_examples)
val_data = SFTDataset(val_examples)

train_loader = DataLoader(
    train_data,
    batch_size=cfg["batch_size"],
    shuffle=True,
    collate_fn=collate
)

val_loader = DataLoader(
    val_data,
    batch_size=cfg["batch_size"],
    shuffle=False,
    collate_fn=collate
)

# ----------------------------------------
# 4. Validation
# ----------------------------------------

def evaluate():
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {
                k: v.cuda()
                for k, v in batch.items()
            }

            output = model(**batch)

            count = (
                batch["labels"][:, 1:] != -100
            ).sum().item()

            total_loss += output.loss.item() * count
            total_tokens += count

    return total_loss / max(total_tokens, 1)

# ----------------------------------------
# 5. Train
# ----------------------------------------

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=cfg["learning_rate"]
)

accum = cfg["gradient_accumulation_steps"]
history = []

best_loss = float("inf")
best_epoch = 0

for epoch in range(1, cfg["epochs"] + 1):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_tokens = 0
    accumulated = 0

    for step, batch in enumerate(train_loader):
        batch = {
            k: v.cuda()
            for k, v in batch.items()
        }

        output = model(**batch)
        loss = output.loss

        count = (
            batch["labels"][:, 1:] != -100
        ).sum().item()

        total_loss += loss.item() * count
        total_tokens += count

        (loss / accum).backward()
        accumulated += 1

        last = step + 1 == len(train_loader)

        if accumulated == accum or last:
            if last and accumulated < accum:
                scale = accum / accumulated
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale)

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters()
                 if p.requires_grad],
                1.0
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0

        if (step + 1) % 30 == 0:
            print(
                f"Epoch {epoch} "
                f"Step {step + 1}/{len(train_loader)} "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    train_loss = total_loss / max(total_tokens, 1)
    val_loss = evaluate()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    print(
        f"\nEpoch {epoch}: "
        f"training={train_loss:.4f}, "
        f"validation={val_loss:.4f}\n",
        flush=True
    )

    checkpoint = OUTPUT / f"epoch_{epoch}"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)

    if val_loss < best_loss:
        best_loss = val_loss
        best_epoch = epoch

        best_dir = OUTPUT / "best"
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
    else:
        print("Validation loss did not improve.")
        print("Early stopping.")
        break

# ----------------------------------------
# 6. Save metrics and graph
# ----------------------------------------

df = pd.DataFrame(history)

df.to_csv(
    RESULTS / "sft_history.csv",
    index=False
)

plt.figure(figsize=(8, 5))

plt.plot(
    df["epoch"],
    df["train_loss"],
    marker="o",
    label="Training loss"
)
plt.plot(
    df["epoch"],
    df["val_loss"],
    marker="o",
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Fatoorti Qwen SFT")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    RESULTS / "sft_loss.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

print("\nQWEN SFT COMPLETED!")
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_loss, 4))
print("Best adapter:", OUTPUT / "best")
