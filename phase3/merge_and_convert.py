"""Merge the best adapter into the 16-bit base, check the merge, and convert it to GGUF Q4_K_M.

Usage (GPU runtime, from the phase3/ folder):
    python merge_and_convert.py --adapter checkpoints/lora/best
    python merge_and_convert.py --adapter fatoorti-team/fatoorti-lora --llama-cpp /content/llama.cpp --push

Steps:
  1. Load the 16-bit base, apply the adapter, merge_and_unload(), save to phase3/checkpoints/merged.
  2. Answer the first --compare-n test questions with the adapter model and the merged model
     (greedy) and save both answers side by side, so you can show the merge changed nothing.
  3. If --llama-cpp is given: convert to GGUF (f16) and quantize to Q4_K_M.
     Otherwise print the exact commands to run.
  4. With --push: upload the .gguf file to the private gguf repo from config.yaml.
"""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import find_repo_root, load_config
from score_hf import answer_questions


def run(command):
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Best adapter folder or Hub id")
    parser.add_argument("--compare-n", type=int, default=5)
    parser.add_argument("--llama-cpp", default=None, help="Path to a built llama.cpp checkout")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required.")

    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / args.config)
    torch.manual_seed(int(cfg["seed"]))

    merged_dir = repo_root / cfg["outputs"]["checkpoints_dir"] / "merged"
    gguf_dir = repo_root / cfg["outputs"]["checkpoints_dir"] / "gguf"
    results_dir = repo_root / cfg["outputs"]["results_dir"] / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Adapter model on the 16-bit base
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=torch.float16, device_map={"": 0})
    adapter_model = PeftModel.from_pretrained(base, args.adapter)
    adapter_model.eval()

    # 2a. Answers from the adapter model, before merging
    max_new_tokens = int(cfg["evaluation"]["max_new_tokens"])
    adapter_answers = answer_questions(adapter_model, tokenizer, cfg, repo_root, max_new_tokens)

    # 1b. Merge and save
    merged = adapter_model.merge_and_unload()
    merged.eval()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"Merged model saved to {merged_dir}")

    # 2b. Answers from the merged model and the comparison
    merged_answers = answer_questions(merged, tokenizer, cfg, repo_root, max_new_tokens)

    rows = []
    same_count = 0
    limit = min(args.compare_n, len(adapter_answers))
    for i in range(limit):
        a = adapter_answers.iloc[i]
        m = merged_answers.iloc[i]
        same = str(a["model_answer"]).strip() == str(m["model_answer"]).strip()
        if same:
            same_count += 1
        rows.append({
            "id": a["id"],
            "question": a["question"],
            "adapter_answer": a["model_answer"],
            "merged_answer": m["model_answer"],
            "identical": same,
        })
    pd.DataFrame(rows).to_csv(results_dir / "adapter_vs_merged.csv", index=False, encoding="utf-8-sig")
    merged_answers.to_csv(results_dir / "answers.csv", index=False, encoding="utf-8-sig")
    print(f"Adapter vs merged: {same_count}/{limit} answers identical")

    del adapter_model, merged, base
    torch.cuda.empty_cache()

    # 3. GGUF conversion and Q4_K_M quantization
    quant = cfg["local_deployment"]["quantization_method"]
    f16_file = gguf_dir / "fatoorti-f16.gguf"
    q_file = gguf_dir / f"fatoorti-{quant}.gguf"

    convert_cmd = ["python", "LLAMA_CPP/convert_hf_to_gguf.py", str(merged_dir), "--outfile", str(f16_file), "--outtype", "f16"]
    quant_cmd = ["LLAMA_CPP/build/bin/llama-quantize", str(f16_file), str(q_file), quant]

    if args.llama_cpp:
        llama = Path(args.llama_cpp)
        convert_cmd[1] = str(llama / "convert_hf_to_gguf.py")
        quant_cmd[0] = str(llama / "build" / "bin" / "llama-quantize")
        run(convert_cmd)
        run(quant_cmd)
    else:
        print("\nllama.cpp path not given. Run these yourself (replace LLAMA_CPP with your llama.cpp folder):")
        print("  " + " ".join(convert_cmd))
        print("  " + " ".join(quant_cmd))

    info = {
        "adapter": args.adapter,
        "merged_dir": str(merged_dir),
        "adapter_vs_merged_identical": f"{same_count}/{limit}",
        "quantization": quant,
    }
    if q_file.exists():
        info["gguf_file"] = q_file.name
        info["gguf_size_gb"] = round(q_file.stat().st_size / 1024**3, 3)
        print(f"GGUF file: {q_file} ({info['gguf_size_gb']} GB)")

    with open(results_dir / "merge_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # 4. Upload
    if args.push:
        if not q_file.exists():
            raise SystemExit("No GGUF file to upload yet.")
        from huggingface_hub import HfApi
        api = HfApi()
        repo_id = cfg["hub"]["gguf_repo"]
        api.create_repo(repo_id, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(q_file), path_in_repo=q_file.name, repo_id=repo_id)
        print(f"Uploaded {q_file.name} to https://huggingface.co/{repo_id} (private)")


if __name__ == "__main__":
    main()
