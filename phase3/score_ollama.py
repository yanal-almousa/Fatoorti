"""Answer the 30 test questions with the local Ollama model and record speed.

Usage (on the laptop, with Ollama running and the model created from app/Modelfile):
    cd phase3
    python score_ollama.py
    python score_ollama.py --model fatoorti:latest

Saves phase3/results/gguf/answers.csv (score columns left empty for the graders)
and phase3/results/gguf/run_info.json with the average generation speed in tokens per second.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import ollama
import pandas as pd

from src.data_prep import (
    build_messages,
    find_repo_root,
    get_bill_context,
    load_bills,
    load_config,
    load_test_set,
    strip_thinking,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Ollama model name (default: local_deployment.ollama_model)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / args.config)

    model_name = args.model if args.model else cfg["local_deployment"]["ollama_model"]
    max_new_tokens = int(cfg["evaluation"]["max_new_tokens"])
    num_ctx = int(cfg["local_deployment"]["ollama_num_ctx"])
    prompt_cfg = cfg.get("prompt", {})
    system_prompt = prompt_cfg.get("system_prompt")

    tests = load_test_set(repo_root / cfg["data"]["test_path"])
    bills_df = None
    if prompt_cfg.get("include_bill_context", False):
        bills_df = load_bills(repo_root / cfg["data"]["bills_path"])

    options = {
        "temperature": 0,
        "seed": int(cfg["seed"]),
        "num_predict": max_new_tokens,
        "num_ctx": num_ctx,
    }

    rows = []
    for _, row in tests.iterrows():
        context = None
        if bills_df is not None:
            context = get_bill_context(row.get("source", ""), bills_df)

        messages = build_messages(row["question"], None, system_prompt, context)

        start = time.perf_counter()
        response = ollama.chat(model=model_name, messages=messages, options=options, think=False)
        wall_seconds = time.perf_counter() - start

        answer = strip_thinking(response["message"]["content"])

        # Ollama reports durations in nanoseconds.
        new_tokens = response.get("eval_count", 0) or 0
        gen_ns = response.get("eval_duration", 0) or 0
        tokens_per_sec = None
        if gen_ns > 0:
            tokens_per_sec = round(new_tokens / (gen_ns / 1e9), 2)

        rows.append({
            "id": row["id"],
            "difficulty": row["difficulty"],
            "should_refuse": str(row["difficulty"]).strip().lower() == "refusal",
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "model_answer": answer,
            "prompt_tokens": response.get("prompt_eval_count"),
            "new_tokens": new_tokens,
            "truncated": response.get("done_reason") == "length",
            "tokens_per_sec": tokens_per_sec,
            "latency_sec": round(wall_seconds, 3),
            "score_grader1": "",
            "score_grader2": "",
            "score_final": "",
            "error_category": "",
            "notes": "",
        })
        print(f"{len(rows)}/30 | {tokens_per_sec} tok/s", flush=True)

    answers = pd.DataFrame(rows)
    out_dir = repo_root / cfg["outputs"]["results_dir"] / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)
    answers.to_csv(out_dir / "answers.csv", index=False, encoding="utf-8-sig")

    speeds = answers["tokens_per_sec"].dropna()
    run_info = {
        "ollama_model": model_name,
        "options": options,
        "include_bill_context": prompt_cfg.get("include_bill_context", False),
        "avg_tokens_per_sec": round(float(speeds.mean()), 2) if len(speeds) else None,
        "median_tokens_per_sec": round(float(speeds.median()), 2) if len(speeds) else None,
        "avg_latency_sec": round(float(answers["latency_sec"].mean()), 3),
        "truncated_answers": int(answers["truncated"].sum()),
        "machine": platform.platform(),
        "note": "Add the laptop GPU/RAM and the output of `ollama ps` here by hand.",
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False)

    print(json.dumps(run_info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
