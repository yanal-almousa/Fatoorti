"""Copy the results of the runs already done in phase_3.ipynb from Google Drive into phase3/results/.

Run it in Colab after mounting the Drive that holds Fatoorti_Phase2 (from the phase3/ folder):
    from google.colab import drive; drive.mount("/content/drive")
    python collect_existing_runs.py
    python collect_existing_runs.py --push      # also upload the LoRA and QLoRA adapters to the private Hub repos

For each run (lora_16bit, qlora_4bit, unsloth_qlora) it:
  - reads trainer_state.json from the last checkpoint and writes history.csv and loss.png
  - records the best validation loss, number of optimizer steps and adapter size in metrics_from_drive.json
It also copies every phase3_*.csv answer file, unchanged, into results/original_runs/.
Training time and peak memory are not in trainer_state.json, so they are not filled in here:
copy them by hand from the notebook output (see results/README.md).
"""

import argparse
import json
import shutil
from pathlib import Path

from src.data_prep import find_repo_root, load_config
from src.train_utils import folder_size_mb, save_history_and_plot

DRIVE_PHASE3 = "/content/drive/MyDrive/Fatoorti_Phase2/qwen_experiment/results/phase3"

# Drive folder name -> results folder name and Hub repo key
RUNS = [
    ("lora_16bit", "lora", "lora_repo"),
    ("qlora_4bit", "qlora", "qlora_repo"),
    ("unsloth_qlora", "unsloth", None),
]


def last_checkpoint(run_dir):
    best = None
    best_step = -1
    for folder in run_dir.glob("checkpoint-*"):
        step_text = folder.name.split("-")[-1]
        if not step_text.isdigit():
            continue
        step = int(step_text)
        if step > best_step:
            best_step = step
            best = folder
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-dir", default=DRIVE_PHASE3)
    parser.add_argument("--push", action="store_true", help="Upload the LoRA and QLoRA adapters (private)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / args.config)
    results_root = repo_root / cfg["outputs"]["results_dir"]
    drive_dir = Path(args.drive_dir)

    if not drive_dir.exists():
        raise SystemExit(f"Not found: {drive_dir}. Mount Google Drive first.")

    # 1. Answer files, copied unchanged
    original_dir = results_root / "original_runs"
    original_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for csv_path in sorted(drive_dir.glob("phase3_*.csv")):
        shutil.copy2(csv_path, original_dir / csv_path.name)
        copied += 1
    print(f"Copied {copied} answer files to {original_dir}")

    # 2. Loss history, best validation loss and adapter size per run
    for drive_name, result_name, hub_key in RUNS:
        run_dir = drive_dir / drive_name
        if not run_dir.exists():
            print(f"{drive_name}: folder not found, skipped")
            continue

        out_dir = results_root / result_name
        out_dir.mkdir(parents=True, exist_ok=True)

        info = {"run": drive_name}
        checkpoint = last_checkpoint(run_dir)
        state_file = None
        if checkpoint is not None:
            state_file = checkpoint / "trainer_state.json"

        if state_file is not None and state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            save_history_and_plot(state["log_history"], out_dir, f"Fatoorti Phase 3 {result_name}")
            info["optimizer_steps"] = state.get("global_step")
            info["best_validation_loss"] = state.get("best_metric")
            info["best_checkpoint"] = state.get("best_model_checkpoint")
        else:
            info["note"] = "trainer_state.json not found; loss curve not recovered"

        adapter_dir = run_dir / "best_adapter"
        if adapter_dir.exists():
            info["adapter_size_mb"] = round(folder_size_mb(adapter_dir, only_weights=True), 2)

        info["train_minutes"] = "copy from notebook output"
        info["peak_gpu_memory_gb"] = "copy from notebook output"

        with open(out_dir / "metrics_from_drive.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        print(f"{drive_name}: {info}")

        # 3. Optional upload of the adapter
        if args.push and hub_key is not None and adapter_dir.exists():
            from huggingface_hub import HfApi
            api = HfApi()
            repo_id = cfg["hub"][hub_key]
            api.create_repo(repo_id, private=True, exist_ok=True)
            api.upload_folder(folder_path=str(adapter_dir), repo_id=repo_id)
            print(f"Uploaded {adapter_dir} to https://huggingface.co/{repo_id} (private)")

    # 4. GGUF size, if the file is there
    gguf = drive_dir / "fatoorti-Q4_K_M.gguf"
    if gguf.exists():
        gguf_dir = results_root / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        size = {"file": gguf.name, "size_gb": round(gguf.stat().st_size / 1024**3, 3)}
        with open(gguf_dir / "gguf_file.json", "w", encoding="utf-8") as f:
            json.dump(size, f, indent=2)
        print(f"GGUF: {size}")


if __name__ == "__main__":
    main()
