"""Train a LoRA adapter (16-bit base) or a QLoRA adapter (4-bit base) on the Fatoorti SFT pairs.

Usage (GPU runtime, from the phase3/ folder):
    python train_lora.py --mode lora
    python train_lora.py --mode qlora
    python train_lora.py --mode qlora --push      # also upload the best adapter to the private Hub repo

Both modes use the same model, data and settings from config.yaml.
The only difference is that qlora loads the base model in 4-bit (bitsandbytes NF4).
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.data_prep import build_training_example, find_repo_root, load_config, load_jsonl
from src.train_utils import (
    PadCollator,
    folder_size_mb,
    save_history_and_plot,
)


class SFTDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length, disable_thinking, system_prompt):
        self.examples = []
        for pair in pairs:
            example = build_training_example(
                tokenizer=tokenizer,
                question=pair["question"],
                answer=pair["answer"],
                max_length=max_length,
                disable_thinking=disable_thinking,
                system_prompt=system_prompt,
            )
            self.examples.append(example)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lora", "qlora"], required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--push", action="store_true", help="Upload the best adapter to the private Hub repo")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (Colab T4 or Kaggle).")

    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / args.config)

    seed = int(cfg["seed"])
    set_seed(seed)

    train_cfg = cfg["training"]
    lora_cfg = cfg["lora"]
    disable_thinking = bool(cfg.get("disable_thinking", True))
    system_prompt = cfg.get("prompt", {}).get("system_prompt")

    run_name = args.mode
    results_dir = repo_root / cfg["outputs"]["results_dir"] / run_name
    checkpoints_dir = repo_root / cfg["outputs"]["checkpoints_dir"] / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer and data
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_pairs = load_jsonl(repo_root / cfg["data"]["train_path"])
    val_pairs = load_jsonl(repo_root / cfg["data"]["validation_path"])
    print(f"Training pairs: {len(train_pairs)} | Validation pairs: {len(val_pairs)}")

    max_length = int(train_cfg["max_length"])
    train_data = SFTDataset(train_pairs, tokenizer, max_length, disable_thinking, system_prompt)
    val_data = SFTDataset(val_pairs, tokenizer, max_length, disable_thinking, system_prompt)

    # 2. Base model (16-bit for LoRA, 4-bit for QLoRA)
    torch.cuda.reset_peak_memory_stats()

    if args.mode == "qlora":
        q_cfg = cfg["qlora"]
        quantization = BitsAndBytesConfig(
            load_in_4bit=bool(q_cfg["load_in_4bit"]),
            bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, q_cfg["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=bool(q_cfg["bnb_4bit_use_double_quant"]),
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_name"],
            quantization_config=quantization,
            device_map={"": 0},
            torch_dtype=torch.float16,
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(train_cfg["gradient_checkpointing"])
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_name"],
            device_map={"": 0},
            torch_dtype=torch.float16,
        )
        if train_cfg["gradient_checkpointing"]:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

    model.config.use_cache = False
    memory_after_load_gb = torch.cuda.memory_allocated() / 1024**3

    # 3. LoRA adapter
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    trainable_params = 0
    total_params = 0
    for param in model.parameters():
        count = param.numel()
        # A 4-bit weight is stored packed, two values per byte.
        if param.__class__.__name__ == "Params4bit":
            count = count * 2
        total_params += count
        if param.requires_grad:
            trainable_params += count
    trainable_percent = 100.0 * trainable_params / total_params
    print(f"Trainable parameters: {trainable_params:,} of {total_params:,} ({trainable_percent:.3f}%)")

    # Rough memory estimate before training: base weights + adapter weights, gradients and Adam states (fp32).
    bytes_per_base_weight = 0.5 if args.mode == "qlora" else 2.0
    base_weights_gb = (total_params - trainable_params) * bytes_per_base_weight / 1024**3
    adapter_training_gb = trainable_params * (4 + 4 + 8) / 1024**3
    estimate_gb = base_weights_gb + adapter_training_gb

    # 4. Train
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
        gradient_checkpointing=bool(train_cfg["gradient_checkpointing"]),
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

    # Score the best checkpoint once more so the reported loss is the one we keep.
    final_eval = trainer.evaluate()

    # 5. Save the best adapter and the measurements
    best_dir = checkpoints_dir / "best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)

    history = save_history_and_plot(trainer.state.log_history, results_dir, f"Fatoorti Phase 3 {args.mode}")

    metrics = {
        "mode": args.mode,
        "model_name": cfg["model_name"],
        "train_pairs": len(train_pairs),
        "validation_pairs": len(val_pairs),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(trainable_percent, 3),
        "optimizer_steps": trainer.state.global_step,
        "train_minutes": round(train_minutes, 2),
        "memory_after_model_load_gb": round(memory_after_load_gb, 2),
        "memory_estimate_before_training_gb": round(estimate_gb, 2),
        "peak_gpu_memory_allocated_gb": round(peak_allocated_gb, 2),
        "peak_gpu_memory_reserved_gb": round(peak_reserved_gb, 2),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_loss": round(float(trainer.state.best_metric), 6),
        "final_eval_loss_of_kept_adapter": round(float(final_eval["eval_loss"]), 6),
        "adapter_size_mb": round(folder_size_mb(best_dir, only_weights=True), 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "settings": {"training": train_cfg, "lora": lora_cfg, "qlora": cfg["qlora"] if args.mode == "qlora" else None},
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"History rows: {len(history)} | Best adapter: {best_dir}")

    # 6. Optional upload
    if args.push:
        repo_key = f"{args.mode}_repo"
        repo_id = cfg["hub"][repo_key]
        trainer.model.push_to_hub(repo_id, private=True)
        tokenizer.push_to_hub(repo_id, private=True)
        print(f"Uploaded the adapter to https://huggingface.co/{repo_id} (private)")


if __name__ == "__main__":
    main()
