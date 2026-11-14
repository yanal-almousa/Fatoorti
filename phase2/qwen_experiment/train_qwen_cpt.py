import json
import math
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
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

ROOT = Path("/content/drive/MyDrive/Fatoorti_Phase2")
QDIR = ROOT / "qwen_experiment"
DATA = ROOT / "data/cpt"
RESULTS = QDIR / "results"
CHECKPOINTS = QDIR / "checkpoints/cpt"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

with open(QDIR / "config.yaml") as f:
    cfg = yaml.safe_load(f)

with open(DATA / "split.json") as f:
    split = json.load(f)

assert torch.cuda.is_available(), "Enable T4 GPU first."

seed = cfg["seed"]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# ----------------------------------------
# 1. Load tokenizer and quantized base model
# ----------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    cfg["model_name"]
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    cfg["model_name"],
    quantization_config=quant_config,
    device_map={"": 0},
    dtype=torch.float16
)

model.config.use_cache = False

print("Qwen loaded successfully!", flush=True)

# ----------------------------------------
# 2. Prepare document sequences
# ----------------------------------------

class CPTDataset(Dataset):
    def __init__(self, filenames):
        self.samples = []

        for filename in filenames:
            text = (DATA / filename).read_text(
                encoding="utf-8"
            )

            ids = tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )["input_ids"]

            ids.append(tokenizer.eos_token_id)

            for start in range(
                0, len(ids), cfg["max_length"]
            ):
                chunk = ids[
                    start:start + cfg["max_length"]
                ]

                if len(chunk) >= 2:
                    self.samples.append(chunk)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate(batch):
    length = max(len(ids) for ids in batch)

    input_ids = torch.full(
        (len(batch), length),
        tokenizer.pad_token_id,
        dtype=torch.long
    )
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)

    for i, ids in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


train_data = CPTDataset(split["train"])
val_data = CPTDataset(split["heldout"])

train_loader = DataLoader(
    train_data,
    batch_size=cfg["batch_size"],
    shuffle=True,
    collate_fn=collate
)

val_loader = DataLoader(
    val_data,
    batch_size=1,
    shuffle=False,
    collate_fn=collate
)

print("Training sequences:", len(train_data))
print("Validation sequences:", len(val_data))

# ----------------------------------------
# 3. Evaluation
# ----------------------------------------

def evaluate(model):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {
                k: v.cuda()
                for k, v in batch.items()
            }

            outputs = model(**batch)

            count = (
                batch["labels"][:, 1:] != -100
            ).sum().item()

            total_loss += outputs.loss.item() * count
            total_tokens += count

    return total_loss / max(total_tokens, 1)


prompts = [
    "قيمة استهلاك الكهرباء",
    "التعرفة الكهربائية المدعومة",
    "الخصم الثابت على فاتورة الكهرباء",
    "رسم النفايات في فاتورة الكهرباء",
    "استهلاك الكهرباء بالكيلوواط ساعة"
]


def save_completions(model, filename):
    model.eval()
    output_rows = []

    for prompt in prompts:
        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        continuation = tokenizer.decode(
            generated[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        output_rows.append({
            "prompt": prompt,
            "completion": continuation
        })

    with open(
        RESULTS / filename, "w", encoding="utf-8"
    ) as f:
        json.dump(
            output_rows, f,
            ensure_ascii=False, indent=2
        )


# ----------------------------------------
# 4. Baseline before continued pretraining
# ----------------------------------------

base_loss = evaluate(model)
base_ppl = math.exp(base_loss)

print("Base validation loss:", round(base_loss, 4))
print("Base perplexity:", round(base_ppl, 4))

save_completions(model, "base_completions.json")

# ----------------------------------------
# 5. Attach LoRA adapters
# ----------------------------------------

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)

lora_cfg = LoraConfig(
    r=cfg["lora_r"],
    lora_alpha=cfg["lora_alpha"],
    lora_dropout=cfg["lora_dropout"],
    target_modules=[
        "q_proj", "k_proj", "v_proj",
        "o_proj", "gate_proj",
        "up_proj", "down_proj"
    ],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_cfg)
model.config.use_cache = False

model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters()
     if p.requires_grad],
    lr=cfg["learning_rate"]
)

accum = cfg["gradient_accumulation_steps"]

history = [{
    "epoch": 0,
    "train_loss": None,
    "val_loss": base_loss,
    "perplexity": base_ppl
}]

best_loss = base_loss
best_epoch = 0

# ----------------------------------------
# 6. Continued pretraining
# ----------------------------------------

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

        outputs = model(**batch)
        loss = outputs.loss

        valid_tokens = (
            batch["labels"][:, 1:] != -100
        ).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

        # Gradient accumulation
        (loss / accum).backward()
        accumulated += 1

        is_last = step + 1 == len(train_loader)

        if accumulated == accum or is_last:
            if is_last and accumulated < accum:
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

        if (step + 1) % 10 == 0:
            print(
                f"Epoch {epoch}, "
                f"Step {step + 1}/{len(train_loader)}, "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    train_loss = total_loss / max(total_tokens, 1)
    val_loss = evaluate(model)
    val_ppl = math.exp(val_loss)

    print(
        f"\nEpoch {epoch}: "
        f"train={train_loss:.4f}, "
        f"validation={val_loss:.4f}, "
        f"perplexity={val_ppl:.4f}\n",
        flush=True
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "perplexity": val_ppl
    })

    # Save a checkpoint after every epoch
    checkpoint = CHECKPOINTS / f"epoch_{epoch}"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)

    if val_loss < best_loss:
        best_loss = val_loss
        best_epoch = epoch

        best = CHECKPOINTS / "best"
        model.save_pretrained(best)
        tokenizer.save_pretrained(best)

        save_completions(
            model, "cpt_completions.json"
        )
    else:
        print("Validation did not improve.")
        print("Stopping early.")
        break

# ----------------------------------------
# 7. Save results and graph
# ----------------------------------------

df = pd.DataFrame(history)

df.to_csv(
    RESULTS / "cpt_history.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.plot(
    df["epoch"],
    df["val_loss"],
    marker="o",
    label="Validation loss"
)
plt.plot(
    df["epoch"],
    df["train_loss"],
    marker="o",
    label="Training loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Fatoorti Qwen Continued Pretraining")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    RESULTS / "cpt_loss.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

print("\nQWEN CPT FINISHED!")
print("Best epoch:", best_epoch)
print("Before perplexity:", round(base_ppl, 4))
print(
    "Best perplexity:",
    round(math.exp(best_loss), 4)
)

print("Results:", RESULTS)
print("Best adapter:", CHECKPOINTS / "best")
