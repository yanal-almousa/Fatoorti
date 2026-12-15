
import re
import ollama

from calculator import calculate_energy
from bill_lookup import get_bill


SYSTEM_PROMPT = """
أنت مساعد فاتورتي، متخصص في شرح فواتير الكهرباء المنزلية الأردنية فقط.
أجب باللغة العربية بأسلوب بسيط وواضح.
اعتمد على المعلومات الموثوقة المتاحة فقط.
لا تخترع أسعاراً أو رسوماً أو معلومات عن الفواتير.
لا تنفذ حسابات التعرفة بنفسك؛ البرنامج يتولى الحسابات.
إذا لم تكن متأكداً من معلومة، وضّح ذلك.
إذا كان السؤال خارج نطاق فواتير الكهرباء المنزلية الأردنية، ارفض الإجابة.
"""


# Keywords used to identify residential electricity questions.
ELECTRICITY_KEYWORDS = [
    "كهرباء", "الكهرباء", "فاتورة", "فواتير", "فاتورتي",
    "تعرفة", "التعرفة", "استهلاك", "استهلاكي",
    "كيلوواط", "كيلو واط", "عداد", "العداد",
    "طاقة", "الطاقة", "دينار", "فلس", "وقود",
    "الدعم", "مدعومة", "مدعوم", "غير مدعومة",
    "شركة الكهرباء", "فرق أسعار الوقود",
    "jepco", "ideco", "kwh", "electricity",
    "electric", "bill", "bills", "tariff",
    "consumption", "meter", "energy"
]


# Explanations of bill charges based on available project sources.
CHARGE_EXPLANATIONS = {
    "rural_fee": (
        "فلس الريف: فلس واحد عن كل كيلوواط ساعة مباعة، "
        "ويُحوّل لدعم مشاريع كهربة الريف الأردني."
    ),

    "fixed_discount": (
        "الدعم النقدي الثابت: دعم شهري مقداره 2.50 دينار "
        "للاستهلاك من 51 إلى 200 كيلوواط ساعة، "
        "و2.00 دينار للاستهلاك من 201 إلى 600 كيلوواط ساعة، "
        "وفق شروط الاستحقاق والاستثناءات."
    ),

    "fuel_difference": (
        "فرق أسعار الوقود: تعرفة إضافية تتغير شهرياً "
        "وتحددها هيئة تنظيم قطاع الطاقة والمعادن."
    ),

    "meter_fee": (
        "لا تتوفر لدينا حالياً معلومات رسمية كافية لشرح رسوم العداد."
    ),

    "tv_fee": (
        "لا تتوفر لدينا حالياً معلومات رسمية كافية لشرح رسوم التلفزيون."
    ),

    "waste_fee": (
        "لا تتوفر لدينا حالياً معلومات رسمية كافية لشرح رسوم النفايات."
    )
}


def is_electricity_related(question):
    """Check whether the question contains residential electricity keywords."""

    question_lower = question.lower()

    return any(
        keyword in question_lower
        for keyword in ELECTRICITY_KEYWORDS
    )


def extract_consumption(question):
    patterns = [
        r'(\d+(?:\.\d+)?)\s*(?:كيلوواط|كيلو واط|kwh)',
        r'(?:استهلاك|استهلاكي)\s*(\d+(?:\.\d+)?)'
    ]

    for pattern in patterns:
        match = re.search(pattern, question, re.IGNORECASE)

        if match:
            return float(match.group(1))

    return None


def extract_bill_id(question):
    match = re.search(r'\bB\d{2}\b', question, re.IGNORECASE)

    if match:
        return match.group(0).upper()

    return None


def detect_tariff_type(question):
    """Detect whether the user explicitly mentioned a tariff type."""

    question_lower = question.lower()

    unsubsidized_terms = [
        "غير مدعومة",
        "غير المدعوم",
        "غير مدعوم",
        "unsubsidized"
    ]

    subsidized_terms = [
        "مدعومة",
        "مدعوم",
        "subsidized"
    ]

    if any(term in question_lower for term in unsubsidized_terms):
        return "unsubsidized"

    if any(term in question_lower for term in subsidized_terms):
        return "subsidized"

    return None


def explain_charge(charge_name, charge_value):
    explanation = CHARGE_EXPLANATIONS.get(
        charge_name,
        "لا يتوفر شرح موثّق لهذا البند حالياً."
    )

    return f"{charge_value:.3f} دينار — {explanation}"


def display_bill(bill):
    print(f"\nفاتورتي: ملخص الفاتورة {bill['bill_id']}")
    print("-" * 40)

    print(f"شركة الكهرباء: {bill['company']}")
    print(f"المدينة: {bill['city']}")
    print(f"شهر الفاتورة: {bill['bill_month']}")

    print(f"\nالاستهلاك: {bill['consumption_kwh']} كيلوواط ساعة")
    print(f"نوع التعرفة: {bill['tariff_type']}")

    print("\nتفاصيل التكاليف:")

    print(f"قيمة الطاقة: {bill['energy_cost']:.3f} دينار")

    print(
        "رسوم العداد: "
        + explain_charge("meter_fee", bill["meter_fee"])
    )

    print(
        "رسوم الريف: "
        + explain_charge("rural_fee", bill["rural_fee"])
    )

    print(
        "رسوم التلفزيون: "
        + explain_charge("tv_fee", bill["tv_fee"])
    )

    print(
        "رسوم النفايات: "
        + explain_charge("waste_fee", bill["waste_fee"])
    )

    print(
        "الدعم النقدي الثابت: "
        + explain_charge("fixed_discount", bill["fixed_discount"])
    )

    print("\nالملخص المالي:")
    print(f"قيمة الفاتورة: {bill['bill_value']:.3f} دينار")
    print(f"التسوية: {bill['settlement']:.3f} دينار")
    print(f"المبلغ المستحق: {bill['amount_due']:.3f} دينار")

    print("-" * 40)

    print("ملاحظة: القيم أعلاه من سجل الفاتورة الأصلي.")

    print(
        "تنبيه: دليل التعرفة المستخدم يبدأ في 2025، "
        "لذلك لا نعتبره إثباتاً لقواعد احتساب الفواتير السابقة لهذا التاريخ.\n"
    )


def answer_with_ai(question):
    response = ollama.chat(
        model="fatoorti",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ],
        think=False,
        options={
            "temperature": 0,
            "num_predict": 250
        }
    )

    return response["message"]["content"]


def calculate_and_display(consumption, tariff_type):
    energy_cost = calculate_energy(
        consumption,
        tariff_type
    )

    tariff_name = (
        "المدعومة"
        if tariff_type == "subsidized"
        else "غير المدعومة"
    )

    print(
        f"\nفاتورتي: تكلفة الطاقة لاستهلاك "
        f"{consumption:g} كيلوواط ساعة "
        f"وفق التعرفة {tariff_name} هي "
        f"{energy_cost:.3f} دينار."
    )

    print("هذه تكلفة الطاقة فقط وليست إجمالي الفاتورة.\n")


def main():
    print("مرحباً بك في فاتورتي!")
    print("مساعدك لشرح فواتير الكهرباء المنزلية الأردنية.")
    print("اكتب exit للخروج.\n")

    while True:
        question = input("أنت: ").strip()

        if question.lower() == "exit":
            print("إلى اللقاء!")
            break

        if not question:
            continue

        try:
            # 1. Look up an actual electricity bill.
            bill_id = extract_bill_id(question)

            if bill_id:
                bill = get_bill(bill_id)

                if bill is None:
                    print(f"\nفاتورتي: لم أجد الفاتورة {bill_id}.\n")
                    continue

                display_bill(bill)
                continue

            # 2. Calculate energy cost using Python.
            consumption = extract_consumption(question)

            if consumption is not None:
                tariff_type = detect_tariff_type(question)

                if tariff_type is None:
                    print("\nما نوع التعرفة؟")
                    print("1. مدعومة")
                    print("2. غير مدعومة")

                    choice = input("اختر 1 أو 2: ").strip()

                    if choice == "1":
                        tariff_type = "subsidized"

                    elif choice == "2":
                        tariff_type = "unsubsidized"

                    else:
                        print("\nاختيار غير صحيح. حاول مرة أخرى.\n")
                        continue

                calculate_and_display(
                    consumption,
                    tariff_type
                )
                continue

            # 3. Reject questions outside the project scope.
            if not is_electricity_related(question):
                print(
                    "\nفاتورتي: عذراً، أنا مختص فقط "
                    "بفواتير الكهرباء المنزلية الأردنية "
                    "والتعرفة واستهلاك الكهرباء.\n"
                )
                continue

            # 4. Answer relevant questions using the local AI model.
            answer = answer_with_ai(question)

            if answer.strip():
                print(f"\nفاتورتي: {answer}\n")
            else:
                print(
                    "\nفاتورتي: لم أتمكن من إنشاء إجابة. "
                    "حاول مرة أخرى.\n"
                )

        except Exception as error:
            print(f"\nحدث خطأ: {error}\n")


if __name__ == "__main__":
    main()
