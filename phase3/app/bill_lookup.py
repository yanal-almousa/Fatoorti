from pathlib import Path
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
BILLS_FILE = APP_DIR / "bills.csv"

bills = pd.read_csv(BILLS_FILE)


def get_bill(bill_id):
    """Find a bill using its ID."""

    result = bills[
        bills["bill_id"].astype(str).str.upper() == bill_id.upper()
    ]

    if result.empty:
        return None

    bill = result.iloc[0]

    return {
        "bill_id": bill["bill_id"],
        "company": bill["company"],
        "city": bill["city"],
        "bill_month": bill["bill_month"],
        "consumption_kwh": bill["billed_kwh"],
        "tariff_type": bill["tariff_type"],
        "energy_cost": bill["consumption_value_jd"],
        "meter_fee": bill["meter_fee_jd"],
        "rural_fee": bill["rural_fils_jd"],
        "tv_fee": bill["tv_fee_jd"],
        "waste_fee": bill["waste_fee_jd"],
        "fixed_discount": bill["fixed_discount_jd"],
        "bill_value": bill["bill_value_jd"],
        "settlement": bill["settlement_jd"],
        "amount_due": bill["amount_due_jd"]
    }


if __name__ == "__main__":
    bill = get_bill("B01")

    if bill:
        for key, value in bill.items():
            print(f"{key}: {value}")
    else:
        print("Bill not found.")
