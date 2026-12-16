import argparse
import random
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import get_bill_context, load_bills, load_jsonl, render_prompt_only


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_mode(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    mode: str,
    few_shot_pairs: list[dict],
    max_new_tokens: int,
    disable_thinking: bool,
    output_csv: Path,
    system_prompt: str = None,
    bills_df: pd.DataFrame = None,
) -> pd.DataFrame:
    rows = []
    shots = few_shot_pairs if mode == "3-shot" else None

    for idx, row in test_df.iterrows():
        q_id = row.get("id", idx + 1)
        question = str(row["question"]).strip()
        expected = str(row.get("expected_answer", "")).strip()
        difficulty = str(row.get("difficulty", "")).strip()

        context = None
        if bills_df is not None:
            context = get_bill_context(row.get("source", ""), bills_df)

        prompt_text = render_prompt_only(
            tokenizer=tokenizer,
            question=question,
            few_shot_pairs=shots,
            disable_thinking=disable_thinking,
            system_prompt=system_prompt,
            context=context,
        )

        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_t = time.perf_counter()

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_t

        gen_tokens = outputs[0][input_len:]
        answer = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        if "<think>" in answer and "</think>" in answer:
            answer = answer.split("</think>")[-1].strip()

        rows.append(
            {
                "id": q_id,
                "mode": mode,
                "difficulty": difficulty,
                "question": question,
                "expected_answer": expected,
                "model_answer": answer,
                "latency_sec": round(elapsed, 4),
                "score": "",
                "notes": "",
            }
        )

    df_out = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"[{mode}] Saved {len(df_out)} rows to {output_csv} | Avg latency: {df_out['latency_sec'].mean():.3f}s")
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--repo-root", type=str, default="..")
    args = parser.parse_args()

    phase3_dir = Path(__file__).resolve().parent
    repo_root = (phase3_dir / args.repo_root).resolve()
    cfg_path = phase3_dir / args.config if not Path(args.config).is_absolute() else Path(args.config)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seed"]))

    model_name = cfg["model_name"]
    disable_thinking = bool(cfg.get("disable_thinking", True))
    max_new_tokens = int(cfg["baseline"]["max_new_tokens"])
    few_shot_count = int(cfg["baseline"]["few_shot_count"])

    test_path = repo_root / cfg["data"]["test_path"]
    train_path = repo_root / cfg["data"]["train_path"]

    test_df = pd.read_csv(test_path, encoding="utf-8-sig")
    train_data = load_jsonl(train_path)

    prompt_cfg = cfg.get("prompt", {})
    system_prompt = prompt_cfg.get("system_prompt")
    bills_df = None
    if prompt_cfg.get("include_bill_context", False):
        bills_df = load_bills(repo_root / cfg["data"]["bills_path"])

    rng = random.Random(int(cfg["seed"]))
    few_shot_pairs = rng.sample(train_data, k=min(few_shot_count, len(train_data)))

    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    results_dir = phase3_dir / "results" / "baseline"
    evaluate_mode(
        model=model,
        tokenizer=tokenizer,
        test_df=test_df,
        mode="zero-shot",
        few_shot_pairs=few_shot_pairs,
        max_new_tokens=max_new_tokens,
        disable_thinking=disable_thinking,
        output_csv=results_dir / "baseline_zero_shot.csv",
        system_prompt=system_prompt,
        bills_df=bills_df,
    )
    evaluate_mode(
        model=model,
        tokenizer=tokenizer,
        test_df=test_df,
        mode="3-shot",
        few_shot_pairs=few_shot_pairs,
        max_new_tokens=max_new_tokens,
        disable_thinking=disable_thinking,
        output_csv=results_dir / "baseline_3_shot.csv",
        system_prompt=system_prompt,
        bills_df=bills_df,
    )


if __name__ == "__main__":
    main()