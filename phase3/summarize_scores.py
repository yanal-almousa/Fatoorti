"""Turn the hand-graded answers.csv files into the numbers for SCOREBOARD.md.

Usage (from the phase3/ folder, after grading):
    python summarize_scores.py

Each grader writes 1 (correct), 0.5 (partly correct) or 0 (wrong) in score_grader1 / score_grader2,
and the agreed score in score_final. Files with an empty score_final are listed as "not graded".
"""

from pathlib import Path

import pandas as pd

from src.data_prep import find_repo_root, load_config


def to_number(value):
    if pd.isna(value) or str(value).strip() == "":
        return None
    return float(value)


def summarize(path):
    df = pd.read_csv(path, encoding="utf-8-sig")

    final_scores = []
    refusal_scores = []
    agree = 0
    both_graded = 0

    for _, row in df.iterrows():
        # eval_baseline.py and Phase 2 files use a single "score" column.
        final = to_number(row.get("score_final"))
        if final is None:
            final = to_number(row.get("score"))
        if final is None:
            continue
        final_scores.append(final)

        is_refusal = str(row.get("should_refuse")).strip().lower() == "true"
        if str(row.get("difficulty")).strip().lower() == "refusal":
            is_refusal = True
        if is_refusal:
            refusal_scores.append(final)

        g1 = to_number(row.get("score_grader1"))
        g2 = to_number(row.get("score_grader2"))
        if g1 is not None and g2 is not None:
            both_graded += 1
            if g1 == g2:
                agree += 1

    result = {"graded": len(final_scores), "total": len(df)}
    if len(final_scores) == 0:
        return result

    result["points"] = sum(final_scores)
    result["accuracy"] = 100.0 * sum(final_scores) / len(final_scores)
    if len(refusal_scores) > 0:
        result["refusal_accuracy"] = 100.0 * sum(refusal_scores) / len(refusal_scores)
    if both_graded > 0:
        result["agreement"] = f"{agree}/{both_graded}"
    if "truncated" in df.columns:
        result["truncated"] = int(df["truncated"].astype(str).str.lower().eq("true").sum())
    if "tokens_per_sec" in df.columns:
        result["tokens_per_sec"] = round(float(df["tokens_per_sec"].dropna().mean()), 2)
    return result


def main():
    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / "config.yaml")
    results_root = repo_root / cfg["outputs"]["results_dir"]

    files = sorted(results_root.rglob("*.csv"))
    print("| Results file | Graded | Points | Accuracy | Refusal accuracy | Grader agreement | Truncated | tok/s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for path in files:
        if path.name == "history.csv" or path.name == "adapter_vs_merged.csv":
            continue
        s = summarize(path)
        name = str(path.relative_to(results_root))
        if s["graded"] == 0:
            print(f"| {name} | not graded | | | | | | |")
            continue
        acc = f"{s['accuracy']:.2f}%"
        ref = f"{s['refusal_accuracy']:.2f}%" if "refusal_accuracy" in s else "n/a"
        print(
            f"| {name} | {s['graded']}/{s['total']} | {s['points']} | {acc} | {ref} | "
            f"{s.get('agreement', 'n/a')} | {s.get('truncated', 'n/a')} | {s.get('tokens_per_sec', 'n/a')} |"
        )


if __name__ == "__main__":
    main()
