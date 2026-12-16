"""Repeat the QLoRA run with Unsloth, keeping the data and settings the same as train_lora.py.

Usage (fresh GPU runtime, from the phase3/ folder):
    pip install unsloth
    python train_unsloth.py

Unsloth must be imported before transformers, so run this in its own runtime,
not in the same Python session as train_lora.py.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must come first

import numpy as np
import torch
from transformers import Trainer, TrainingArguments

from src.data_prep import find_repo_root, load_config, load_jsonl
from src.train_utils import PadCollator, folder_size_mb, save_history_and_plot
from train_lora import SFTDataset

# Qwen3 linear layers. This is the same set that target_modules="all-linear" picks in train_lora.py.
QWEN_LINEAR_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (Colab T4 or Kaggle).")

    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / args.config)

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_cfg = cfg["training"]
    lora_cfg = cfg["lora"]
    unsloth_cfg = cfg["unsloth"]
    disable_thinking = bool(cfg.get("disable_thinking", True))
    system_prompt = cfg.get("prompt", {}).get("system_prompt")
    max_length = int(train_cfg["max_length"])

    results_dir = repo_root / cfg["outputs"]["results_dir"] / "unsloth"
    checkpoints_dir = repo_root / cfg["outputs"]["checkpoints_dir"] / "unsloth"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=unsloth_cfg["model_name"],
        max_seq_length=max_length,
        load_in_4bit=bool(unsloth_cfg["load_in_4bit"]),
        dtype=None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        target_modules=QWEN_LINEAR_MODULES,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    memory_after_load_gb = torch.cuda.memory_allocated() / 1024**3

    trainable_params = 0
    for param in model.parameters():
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"Trainable parameters: {trainable_params:,}")

    train_pairs = load_jsonl(repo_root / cfg["data"]["train_path"])
    val_pairs = load_jsonl(repo_root / cfg["data"]["validation_path"])
    train_data = SFTDataset(train_pairs, tokenizer, max_length, disable_thinking, system_prompt)
    val_data = SFTDataset(val_pairs, tokenizer, max_length, disable_thinking, system_prompt)

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        seed=seed,
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_steps=int(train_cfg["warmup_steps"]),
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        weight_decay=float(train_cfg["weight_decay"]),
        fp16=bool(train_cfg["fp16"]),
        eval_strategy="steps",
        eval_steps=int(train_cfg["eval_steps"]),
        save_strategy="steps",
        save_steps=int(train_cfg["save_steps"]),
        logging_steps=int(train_cfg["logging_steps"]),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )

    torch.cuda.synchronize()
    start = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    train_minutes = (time.perf_counter() - start) / 60

    peak_allocated_gb = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1024**3
    final_eval = trainer.evaluate()

    best_dir = checkpoints_dir / "best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)

    save_history_and_plot(trainer.state.log_history, results_dir, "Fatoorti Phase 3 Unsloth QLoRA")

    metrics = {
        "mode": "unsloth_qlora",
        "model_name": unsloth_cfg["model_name"],
        "trainable_params": trainable_params,
        "optimizer_steps": trainer.state.global_step,
        "train_minutes": round(train_minutes, 2),
        "memory_after_model_load_gb": round(memory_after_load_gb, 2),
        "peak_gpu_memory_allocated_gb": round(peak_allocated_gb, 2),
        "peak_gpu_memory_reserved_gb": round(peak_reserved_gb, 2),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_loss": round(float(trainer.state.best_metric), 6),
        "final_eval_loss_of_kept_adapter": round(float(final_eval["eval_loss"]), 6),
        "adapter_size_mb": round(folder_size_mb(best_dir, only_weights=True), 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "settings": {"training": train_cfg, "lora": lora_cfg, "unsloth": unsloth_cfg},
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
