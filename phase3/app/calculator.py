
def calculate_energy(consumption, tariff_type):
    """
    Calculate residential electricity energy cost.
    Supports subsidized and unsubsidized tariffs.
    """

    if consumption < 0:
        raise ValueError("Consumption cannot be negative.")

    cost = 0.0

    if tariff_type == "subsidized":
        first = min(consumption, 300)
        second = min(max(consumption - 300, 0), 300)
        third = max(consumption - 600, 0)

        cost = (
            first * 0.050
            + second * 0.100
            + third * 0.200
        )

    elif tariff_type == "unsubsidized":
        first = min(consumption, 1000)
        second = max(consumption - 1000, 0)

        cost = (
            first * 0.120
            + second * 0.150
        )

    else:
        raise ValueError("Invalid tariff type.")

    return round(cost, 3)


if __name__ == "__main__":
    test_values = [100, 300, 400, 600, 700, 1000, 1200]

    for kwh in test_values:
        subsidized = calculate_energy(kwh, "subsidized")
        unsubsidized = calculate_energy(kwh, "unsubsidized")

        print(f"\nConsumption: {kwh} kWh")
        print(f"Subsidized: {subsidized:.3f} JD")
        print(f"Unsubsidized: {unsubsidized:.3f} JD")
