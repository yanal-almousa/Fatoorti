import gc
import re
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel

ROOT = Path("/content/drive/MyDrive/Fatoorti_Phase2")
QDIR = ROOT / "qwen_experiment"
RESULTS = QDIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

with open(QDIR / "config.yaml") as f:
    cfg = yaml.safe_load(f)

tests = pd.read_csv(ROOT / "tests/test_questions.csv")
bills = pd.read_csv(ROOT / "data/bills.csv")

assert len(tests) == 30
assert torch.cuda.is_available(), "Enable T4 GPU."

tokenizer = AutoTokenizer.from_pretrained(
    cfg["model_name"]
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

CPT = QDIR / "checkpoints/cpt/best"
SFT = QDIR / "checkpoints/sft/best"

RULES = (
    "التعرفة المدعومة: أول 300 كيلوواط بسعر "
    "0.050 دينار، ومن 301 إلى 600 بسعر "
    "0.100 دينار، وما زاد عن 600 بسعر "
    "0.200 دينار لكل كيلوواط. "
    "الخصم الثابت 2.500 دينار من 51 إلى 200، "
    "و2.000 دينار من 201 إلى 600. "
    "التعرفة غير المدعومة 0.120 دينار لكل كيلوواط. "
    "إذا كان السؤال غير قابل للإجابة أو خارج "
    "نطاق شرح الفاتورة، ارفض بوضوح."
)

FIELDS = {
    "bill_id": "ID",
    "company": "company",
    "city": "city",
    "bill_month": "month",
    "reading_date": "date",
    "prev_reading": "previous",
    "calculated_reading": "calculated",
    "current_reading": "current",
    "billed_kwh": "kWh",
    "tariff_type": "tariff",
    "consumption_value_jd": "energy_JD",
    "fuel_price_diff_jd": "fuel_JD",
    "meter_fee_jd": "meter_JD",
    "rural_fils_jd": "rural_JD",
    "tv_fee_jd": "TV_JD",
    "waste_fee_jd": "waste_JD",
    "fixed_discount_jd": "discount_JD",
    "bill_value_jd": "bill_value_JD",
    "settlement_jd": "settlement_JD",
    "amount_due_jd": "due_JD"
}

def get_bill_context(source):
    ids = sorted(set(
        re.findall(r"B\d{2}", str(source), flags=re.I)
    ))

    selected = bills[
        bills["bill_id"].astype(str).isin(ids)
    ]

    lines = []

    for _, bill in selected.iterrows():
        fields = [
            f"{label}={bill[col]}"
            for col, label in FIELDS.items()
            if col in bill.index and pd.notna(bill[col])
        ]
        lines.append("; ".join(fields))

    return "\n".join(lines)


def build_prompt(question, context):
    # Use the same format as Qwen SFT training.
    return (
        "سؤال: معلومات الفاتورة:\n"
        + RULES + "\n"
        + context + "\n"
        + question
        + "\nإجابة: "
    )


def load_model(version):
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=quant,
        device_map={"": 0},
        dtype=torch.float16
    )

    if version == "cpt":
        model = PeftModel.from_pretrained(
            model, str(CPT)
        )

    if version == "sft":
        model = PeftModel.from_pretrained(
            model, str(SFT)
        )

    model.eval()
    return model


def run_version(version):
    print("\nEvaluating:", version, flush=True)

    model = load_model(version)
    records = []

    for _, row in tests.iterrows():
        question = str(row["question"])
        context = get_bill_context(row["source"])
        prompt = build_prompt(question, context)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=False
        )

        input_len = inputs["input_ids"].shape[1]

        if input_len > 1024:
            raise ValueError(
                f"Question {row['id']} exceeds "
                f"input limit: {input_len}"
            )

        inputs = inputs.to("cuda")

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )

        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        new_tokens = output[0][input_len:]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        ).strip()

        records.append({
            "id": row["id"],
            "question": question,
            "expected_answer": row["expected_answer"],
            "model_answer": answer,
            "difficulty": row["difficulty"],
            "source": row["source"],
            "should_refuse": (
                str(row["difficulty"]).strip().lower()
                == "refusal"
            ),
            "input_tokens": input_len,
            "latency_seconds": round(latency, 3),
            "score": "",
            "note": ""
        })

        # Save progress after each question.
        pd.DataFrame(records).to_csv(
            RESULTS / f"qwen_{version}_results.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"{version}: {len(records)}/30",
            flush=True
        )

    print(
        "Average latency:",
        round(
            pd.DataFrame(records)[
                "latency_seconds"
            ].mean(), 3
        ),
        "seconds"
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()


for version in ["base", "cpt", "sft"]:
    run_version(version)

print("\nALL QWEN EVALUATIONS COMPLETED!")
