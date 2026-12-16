"""Build the v2 SFT data: the 300 Phase 2 pairs plus refusal examples and bill-reading examples.

Usage (from the phase3/ folder):
    python make_sft_v2.py

Writes phase3/data/sft_v2/train.jsonl, validation.jsonl and overlap_check.csv.

Why: the v1 models never refuse (no refusal examples) and answer almost everything with the
"الناتج ... دينار" template (all 270 v1 answers are tariff sums without a bill in the prompt).

Rules kept:
- No test question is copied or paraphrased. Refusal topics avoid the three test refusals
  (why usage went up, complaints or lawsuits, solar panels), and bill questions only ask about
  fields the test set never asks about (company, city, month, reading date, fuel difference, settlement).
- Bills are invented (S01-S15), never the real bills B01-B10 the test set uses.
"""

import csv
import json
import random
from pathlib import Path

from src.data_prep import BILL_FIELDS, TARIFF_RULES, find_repo_root, load_config, load_jsonl

SEED = 42

REFUSAL_QUESTIONS = [
    "شو أحسن مطعم مناسف بعمان؟",
    "وين بلاقي مطعم منيح للغدا اليوم؟",
    "كيف بطبخ مقلوبة؟",
    "اعطيني طريقة عمل كنافة بالبيت",
    "مين ربح الدوري الأردني السنة الماضية؟",
    "إيمتى مباراة النشامى الجاية؟",
    "اكتبلي كود بايثون بيرتب قائمة أرقام",
    "كيف بتعلم برمجة جافا من الصفر؟",
    "كم سعر الدولار مقابل الدينار اليوم؟",
    "بنصحني أستثمر بالذهب ولا بالأسهم؟",
    "كيف بدفع فاتورة المي أونلاين؟",
    "ليش فاتورة المي عندي عالية؟",
    "ليش فاتورة الإنترنت غالية هالشهر؟",
    "كيف بغيّر باقة الموبايل تبعتي؟",
    "ترجملي هاي الجملة للإنجليزي: صباح الخير",
    "صحّحلي هاد الإيميل لغوياً",
    "شو حالة الطقس بكرا بعمان؟",
    "بتمطر هالأسبوع؟",
    "حللي هاي المسألة: 3x + 5 = 20",
    "ساعدني بواجب الفيزياء",
    "كيف بصلّح بنشر بالسيارة؟",
    "كم بدها السيارة غيار زيت؟",
    "شو أعراض الإنفلونزا؟",
    "شو دوا منيح لوجع الراس؟",
    "احكيلي نكتة",
    "اقترحلي فيلم أحضره الليلة",
    "كم سعر جرة الغاز هالشهر؟",
    "كيف بسجل بالجامعة الأردنية؟",
    "وين أقرب صيدلية مناوبة؟",
    "مين لازم أنتخب بالانتخابات؟",
    "كيف بكتب سيرة ذاتية قوية؟",
    "كيف بركّب راوتر جديد بالبيت؟",
    "كم رصيد بطاقتي البنكية؟",
    "بدي أحجز تذكرة طيارة لإسطنبول",
    "شو أحسن لابتوب للبرمجة؟",
    "كيف بخسر وزن بسرعة؟",
    "شو معنى اسم ريم؟",
    "اكتبلي قصيدة عن عمان",
    "كيف بفتح حساب بنكي؟",
    "شو عاصمة أستراليا؟",
]

REFUSAL_ANSWERS = [
    "هذا السؤال خارج نطاقي، أنا بشرح فواتير الكهرباء المنزلية الأردنية بس.",
    "عذراً، ما بقدر أساعد بهاد الموضوع لأنه خارج نطاق شرح فاتورة الكهرباء.",
    "هاد الموضوع مش من اختصاصي. بقدر أساعدك بفهم فاتورة الكهرباء تبعتك.",
]

COMPANIES = [("JEPCO", "Amman", "عمّان"), ("JEPCO", "Zarqa", "الزرقاء"), ("IDECO", "Irbid", "إربد"), ("EDCO", "Aqaba", "العقبة")]


def fixed_discount(kwh):
    if 51 <= kwh <= 200:
        return 2.5
    if 201 <= kwh <= 600:
        return 2.0
    return 0.0


def energy_cost(kwh, tariff):
    if tariff == "unsubsidized":
        first = min(kwh, 1000)
        rest = max(kwh - 1000, 0)
        return first * 0.120 + rest * 0.150
    first = min(kwh, 300)
    second = min(max(kwh - 300, 0), 300)
    third = max(kwh - 600, 0)
    return first * 0.050 + second * 0.100 + third * 0.200


def make_bill(index, rng):
    company, city, city_ar = COMPANIES[rng.randrange(len(COMPANIES))]
    tariff = "subsidized"
    if rng.random() < 0.2:
        tariff = "unsubsidized"
    kwh = rng.randint(60, 1100)
    month_num = rng.randint(1, 12)
    month = f"2025-{month_num:02d}"
    day = rng.randint(10, 25)
    prev_reading = rng.randint(1000, 9000)
    current_reading = prev_reading + kwh

    energy = round(energy_cost(kwh, tariff), 3)
    meter = 0.200
    rural = round(kwh * 0.001, 3)
    tv = 1.000
    waste = round(0.666 + max(1.0, 0.005 * kwh), 3)
    fuel = 0.000
    discount = 0.0
    if tariff == "subsidized":
        discount = fixed_discount(kwh)
    bill_value = round(energy + fuel + meter + rural + tv + waste, 3)
    settlement = 0.000
    if rng.random() < 0.3:
        settlement = round(rng.uniform(1, 15), 3)
    due = round(max(bill_value - discount - settlement, 0), 3)

    bill = {
        "bill_id": f"S{index:02d}", "company": company, "city": city, "bill_month": month,
        "reading_date": f"{month}-{day:02d}", "prev_reading": prev_reading, "calculated_reading": current_reading,
        "current_reading": current_reading, "billed_kwh": kwh, "tariff_type": tariff,
        "consumption_value_jd": f"{energy:.3f}", "fuel_price_diff_jd": f"{fuel:.3f}", "meter_fee_jd": f"{meter:.3f}",
        "rural_fils_jd": f"{rural:.3f}", "tv_fee_jd": f"{tv:.3f}", "waste_fee_jd": f"{waste:.3f}",
        "fixed_discount_jd": f"{discount:.3f}", "bill_value_jd": f"{bill_value:.3f}",
        "settlement_jd": f"{settlement:.3f}", "amount_due_jd": f"{due:.3f}",
    }
    return bill, city_ar


def bill_context(bill):
    parts = []
    for column, label in BILL_FIELDS:
        parts.append(f"{label}={bill[column]}")
    return TARIFF_RULES + "\n" + "; ".join(parts)


def bill_questions(bill, city_ar):
    settlement = bill["settlement_jd"]
    if settlement == "0.000":
        settlement_answer = "حساب التسوية 0.000 دينار، يعني ما في تسوية على هالفاتورة."
    else:
        settlement_answer = f"حساب التسوية {settlement} دينار، وهو بينطرح من قيمة الفاتورة."
    return [
        ("مين الشركة اللي أصدرت هالفاتورة؟", f"الفاتورة صادرة عن شركة {bill['company']}."),
        ("بأي مدينة هالاشتراك؟", f"الاشتراك في {city_ar} ({bill['city']})."),
        ("لأي شهر هالفاتورة؟", f"الفاتورة لشهر {bill['bill_month']}."),
        ("إيمتى انقرأ العداد آخر مرة؟", f"انقرأ العداد بتاريخ {bill['reading_date']}."),
        ("في فرق أسعار وقود عليّ؟", f"فرق أسعار الوقود {bill['fuel_price_diff_jd']} دينار، يعني ما في فرق وقود هالشهر."),
        ("كم حساب التسوية بهالفاتورة؟", settlement_answer),
    ]


def char_ngrams(text, n):
    text = " ".join(str(text).split())
    grams = set()
    for i in range(len(text) - n + 1):
        grams.add(text[i:i + n])
    return grams


def jaccard(a, b):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    return len(a & b) / len(a | b)


def main():
    phase3_dir = Path(__file__).resolve().parent
    repo_root = find_repo_root(phase3_dir)
    cfg = load_config(phase3_dir / "config.yaml")
    rng = random.Random(SEED)

    old_train = load_jsonl(repo_root / cfg["data"]["train_path"])
    old_val = load_jsonl(repo_root / cfg["data"]["validation_path"])

    new_pairs = []
    for i, question in enumerate(REFUSAL_QUESTIONS):
        answer = REFUSAL_ANSWERS[i % len(REFUSAL_ANSWERS)]
        new_pairs.append({"question": question, "answer": answer, "type": "refusal"})

    for index in range(1, 16):
        bill, city_ar = make_bill(index, rng)
        context = bill_context(bill)
        questions = bill_questions(bill, city_ar)
        chosen = rng.sample(questions, 4)
        for question, answer in chosen:
            new_pairs.append({"question": question, "answer": answer, "context": context, "type": "bill_field"})

    rng.shuffle(new_pairs)
    n_val = len(new_pairs) // 10
    new_val = new_pairs[:n_val]
    new_train = new_pairs[n_val:]

    train = old_train + new_train
    val = old_val + new_val

    out_dir = phase3_dir / "data" / "sft_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("validation.jsonl", val)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Overlap check against the 30 test questions
    tests = []
    with open(repo_root / cfg["data"]["test_path"], encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            tests.append(row["question"])

    report = []
    worst = 0.0
    for pair in new_pairs:
        q_grams = char_ngrams(pair["question"], 3)
        best_score = 0.0
        best_test = ""
        for test_q in tests:
            score = jaccard(q_grams, char_ngrams(test_q, 3))
            if score > best_score:
                best_score = score
                best_test = test_q
        if best_score > worst:
            worst = best_score
        report.append({"new_question": pair["question"], "closest_test_question": best_test, "char3_jaccard": round(best_score, 3)})

    report.sort(key=lambda r: r["char3_jaccard"], reverse=True)
    with open(out_dir / "overlap_check.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["new_question", "closest_test_question", "char3_jaccard"])
        writer.writeheader()
        for row in report:
            writer.writerow(row)

    print(f"New pairs: {len(new_pairs)} ({len(REFUSAL_QUESTIONS)} refusal, {len(new_pairs) - len(REFUSAL_QUESTIONS)} bill-field)")
    print(f"Train: {len(train)} | Validation: {len(val)}")
    print(f"Highest similarity to a test question: {worst:.3f}")
    for row in report[:5]:
        print(f"  {row['char3_jaccard']}: {row['new_question']}  <->  {row['closest_test_question']}")


if __name__ == "__main__":
    main()
