"""Shared data and prompt helpers for Phase 3.

Every script (baseline, training, scoring) builds prompts through this file,
so all model versions see exactly the same prompt format.
"""

import json
import re
from pathlib import Path

import pandas as pd
import yaml


DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد فاتورتي، متخصص في شرح فواتير الكهرباء المنزلية الأردنية فقط. "
    "أجب باللغة العربية بإيجاز ودقة. "
    "إذا كان السؤال خارج هذا النطاق أو لا تتوفر معلومات كافية للإجابة، ارفض بوضوح."
)

# Same tariff summary that Phase 2 scoring put in front of each test question.
TARIFF_RULES = (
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

# Bill columns shown to the model, with the short labels Phase 2 used.
BILL_FIELDS = [
    ("bill_id", "ID"),
    ("company", "company"),
    ("city", "city"),
    ("bill_month", "month"),
    ("reading_date", "date"),
    ("prev_reading", "previous"),
    ("calculated_reading", "calculated"),
    ("current_reading", "current"),
    ("billed_kwh", "kWh"),
    ("tariff_type", "tariff"),
    ("consumption_value_jd", "energy_JD"),
    ("fuel_price_diff_jd", "fuel_JD"),
    ("meter_fee_jd", "meter_JD"),
    ("rural_fils_jd", "rural_JD"),
    ("tv_fee_jd", "TV_JD"),
    ("waste_fee_jd", "waste_JD"),
    ("fixed_discount_jd", "discount_JD"),
    ("bill_value_jd", "bill_value_JD"),
    ("settlement_jd", "settlement_JD"),
    ("amount_due_jd", "due_JD"),
]


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"{config_path} is empty.")
    return cfg


def find_repo_root(start_dir):
    # The repo root is the first parent folder that holds both phase2/ and phase3/.
    folder = Path(start_dir).resolve()
    while True:
        if (folder / "phase2").is_dir() and (folder / "phase3").is_dir():
            return folder
        if folder.parent == folder:
            raise FileNotFoundError("Could not find the repository root.")
        folder = folder.parent


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            rows.append(json.loads(line))
    return rows


def load_test_set(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if len(df) != 30:
        raise ValueError(f"Expected 30 test questions, found {len(df)} in {path}")
    return df


def load_bills(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str)


def get_bill_context(source, bills_df):
    """Return the tariff rules plus the bills named in the source column (e.g. 'B07: ...')."""
    if bills_df is None:
        return ""

    bill_ids = []
    for found in re.findall(r"B\d{2}", str(source), flags=re.IGNORECASE):
        bill_id = found.upper()
        if bill_id not in bill_ids:
            bill_ids.append(bill_id)
    bill_ids.sort()

    lines = [TARIFF_RULES]
    for bill_id in bill_ids:
        match = bills_df[bills_df["bill_id"].astype(str).str.upper() == bill_id]
        if len(match) == 0:
            continue
        bill = match.iloc[0]

        parts = []
        for column, label in BILL_FIELDS:
            if column not in bill.index:
                continue
            value = bill[column]
            if pd.isna(value):
                continue
            parts.append(f"{label}={value}")
        lines.append("; ".join(parts))

    return "\n".join(lines)


def build_user_message(question, context=None):
    question = str(question).strip()
    if context:
        return "معلومات الفاتورة:\n" + context + "\n\nالسؤال: " + question
    return question


def build_messages(question, few_shot_pairs=None, system_prompt=None, context=None):
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM_PROMPT

    messages = [{"role": "system", "content": system_prompt}]

    if few_shot_pairs:
        for pair in few_shot_pairs:
            messages.append({"role": "user", "content": str(pair["question"]).strip()})
            messages.append({"role": "assistant", "content": str(pair["answer"]).strip()})

    messages.append({"role": "user", "content": build_user_message(question, context)})
    return messages


def render_prompt_only(
    tokenizer,
    question,
    few_shot_pairs=None,
    disable_thinking=True,
    system_prompt=None,
    context=None,
):
    """Chat-template prompt that ends where the assistant answer starts."""
    messages = build_messages(question, few_shot_pairs, system_prompt, context)

    extra = {}
    if disable_thinking:
        # Qwen3 then writes an empty <think></think> block and answers directly.
        extra["enable_thinking"] = False

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **extra,
    )


def build_training_example(tokenizer, question, answer, max_length, disable_thinking=True, system_prompt=None):
    """Token ids for one SFT pair, with the loss only on the answer tokens."""
    prompt_text = render_prompt_only(
        tokenizer=tokenizer,
        question=question,
        few_shot_pairs=None,
        disable_thinking=disable_thinking,
        system_prompt=system_prompt,
    )
    answer_text = str(answer).strip() + "<|im_end|>"

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        raise ValueError(f"Example is {len(input_ids)} tokens, longer than max_length={max_length}")

    labels = []
    for _ in prompt_ids:
        labels.append(-100)
    for token_id in answer_ids:
        labels.append(token_id)

    attention_mask = []
    for _ in input_ids:
        attention_mask.append(1)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def strip_thinking(text):
    text = str(text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()
