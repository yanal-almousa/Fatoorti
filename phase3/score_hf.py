"""Answer the 30 test questions with a Hugging Face model version and save the answers for grading.

Usage (GPU runtime, from the phase3/ folder):
    python score_hf.py --name lora     --adapter checkpoints/lora/best
    python score_hf.py --name qlora    --adapter checkpoints/qlora/best   --load-in-4bit
    python score_hf.py --name unsloth  --adapter checkpoints/unsloth/best --load-in-4bit
    python score_hf.py --name merged   --model   checkpoints/merged

--adapter also accepts a Hub id such as fatoorti-team/fatoorti-lora.
Every version uses the same prompt, greedy decoding and the same max_new_tokens,
so the answers can be compared fairly. The score columns are left empty for the human graders.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data_prep import (
    find_repo_root,
    get_bill_context,
    load_bills,
    load_config,
    load_test_set,
    render_prompt_only,
    strip_thinking,
)


def load_model(cfg, model_path, adapter, load_in_4bit):
    kwargs = {"device_map": {"": 0}, "torch_dtype": torch.float16}
    if load_in_4bit:
        q_cfg = cfg["qlora"]
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, q_cfg["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=bool(q_cfg["bnb_4bit_use_double_quant"]),
        )

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)

    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)

    model.eval()
    return model


def answer_questions(model, tokenizer, cfg, repo_root, max_new_tokens):
    """Shared by score_hf.py and merge_and_convert.py so both use the identical prompt."""
    tests = load_test_set(repo_root / cfg["data"]["test_path"])
    disable_thinking = bool(cfg.get("disable_thinking", True))
    prompt_cfg = cfg.get("prompt", {})
    system_prompt = prompt_cfg.get("system_prompt")

    bills_df = None
    if prompt_cfg.get("include_bill_context", False):
        bills_df = load_bills(repo_root / cfg["data"]["bills_path"])

    rows = []
    for _, row in tests.iterrows():
        context = None
        if bills_df is not None:
            context = get_bill_context(row.get("source", ""), bills_df)

        prompt = render_prompt_only(
            tokenizer=tokenizer,
            question=row["question"],
            few_shot_pairs=None,
            disable_thinking=disable_thinking,
            system_prompt=system_prompt,
            context=context,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        input_len = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        new_tokens = output[0][input_len:]
        answer = strip_thinking(tokenizer.decode(new_tokens, skip_special_tokens=True))

        # If the model used every allowed token without stopping, the answer was cut off.
        hit_limit = len(new_tokens) >= max_new_tokens and int(new_tokens[-1]) != tokenizer.eos_token_id

        rows.append({
            "id": row["id"],
            "difficulty": row["difficulty"],
            "should_refuse": str(row["difficulty"]).strip().lower() == "refusal",
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "model_answer": answer,
            "input_tokens": input_len,
            "new_tokens": len(new_tokens),
            "truncated": hit_limit,
            "latency_sec": round(latency, 3),
            "score_grader1": "",
            "score_grader2": "",
            "score_final": "",
            "error_category": "",
            "notes": "",
        })
        print(f"{len(rows)}/30 done", flush=True)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Folder name under phase3/results/, e.g. lora")
    parser.add_argument("--model", default=None, help="Base or merged model path (default: model_name in config)")
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder or Hub id")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load the base in 4-bit, as QLoRA was trained")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required.")

    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / args.config)
    torch.manual_seed(int(cfg["seed"]))

    model_path = args.model if args.model else cfg["model_name"]
    tokenizer_path = args.adapter if args.adapter else model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(cfg, model_path, args.adapter, args.load_in_4bit)
    max_new_tokens = int(cfg["evaluation"]["max_new_tokens"])
    answers = answer_questions(model, tokenizer, cfg, repo_root, max_new_tokens)

    out_dir = repo_root / cfg["outputs"]["results_dir"] / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    answers.to_csv(out_dir / "answers.csv", index=False, encoding="utf-8-sig")

    run_info = {
        "name": args.name,
        "model": model_path,
        "adapter": args.adapter,
        "load_in_4bit": args.load_in_4bit,
        "decoding": "greedy",
        "max_new_tokens": max_new_tokens,
        "include_bill_context": cfg.get("prompt", {}).get("include_bill_context", False),
        "truncated_answers": int(answers["truncated"].sum()),
        "avg_latency_sec": round(float(answers["latency_sec"].mean()), 3),
        "gpu_name": torch.cuda.get_device_name(0),
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False)

    print(json.dumps(run_info, indent=2, ensure_ascii=False))
    print(f"Saved {out_dir / 'answers.csv'}. Fill the score columns by hand, then run summarize_scores.py.")


if __name__ == "__main__":
    main()
