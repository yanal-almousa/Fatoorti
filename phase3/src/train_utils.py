"""Small helpers shared by train_lora.py and train_unsloth.py."""

from pathlib import Path

import pandas as pd


class PadCollator:
    """Pads a batch to its longest example. Padded label positions are -100, so they add no loss."""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        import torch

        longest = 0
        for example in batch:
            if len(example["input_ids"]) > longest:
                longest = len(example["input_ids"])

        input_ids = torch.full((len(batch), longest), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), longest), dtype=torch.long)
        labels = torch.full((len(batch), longest), -100, dtype=torch.long)

        for row, example in enumerate(batch):
            length = len(example["input_ids"])
            input_ids[row, :length] = torch.tensor(example["input_ids"])
            attention_mask[row, :length] = torch.tensor(example["attention_mask"])
            labels[row, :length] = torch.tensor(example["labels"])

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def folder_size_mb(folder, only_weights=False):
    total = 0
    for path in Path(folder).rglob("*"):
        if not path.is_file():
            continue
        if only_weights and path.suffix not in (".safetensors", ".bin"):
            continue
        total += path.stat().st_size
    return total / 1024**2


def save_history_and_plot(log_history, results_dir, title):
    """Write the train/validation loss per step to history.csv and draw loss.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for entry in log_history:
        if "loss" in entry and "step" in entry:
            rows.append({"step": entry["step"], "epoch": entry.get("epoch"), "train_loss": entry["loss"], "eval_loss": None})
        if "eval_loss" in entry and "step" in entry:
            rows.append({"step": entry["step"], "epoch": entry.get("epoch"), "train_loss": None, "eval_loss": entry["eval_loss"]})

    history = pd.DataFrame(rows, columns=["step", "epoch", "train_loss", "eval_loss"])
    history.to_csv(Path(results_dir) / "history.csv", index=False)

    train_points = history.dropna(subset=["train_loss"])
    eval_points = history.dropna(subset=["eval_loss"])

    plt.figure(figsize=(8, 5))
    plt.plot(train_points["step"], train_points["train_loss"], marker="o", label="Training loss")
    plt.plot(eval_points["step"], eval_points["eval_loss"], marker="o", label="Validation loss")
    plt.xlabel("Optimizer step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(Path(results_dir) / "loss.png", dpi=150, bbox_inches="tight")
    plt.close()

    return history
