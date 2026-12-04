
import pandas as pd


def prepare_model_data(df):
    """
    Prepare the cleaned EV dataset for regression modelling.

    Removes invalid records, duplicate VINs and columns
    that should not be used as model features.
    """

    data = df.copy()
    initial_rows = len(data)

    removal_log = []

    def record_removal(stage, before):
        removed = before - len(data)
        removal_log.append({
            "Stage": stage,
            "Rows removed": removed,
            "Rows remaining": len(data)
        })

    # 1. Remove missing essential values
    before = len(data)
    essential = [
        "vin", "make", "model", "year",
        "price_usd", "mileage_miles"
    ]
    data = data.dropna(subset=essential)
    record_removal("Missing essential values", before)

    # 2. Remove invalid prices
    before = len(data)
    data = data[data["price_usd"] >= 1000]
    record_removal("Invalid prices", before)

    # 3. Remove invalid mileage
    before = len(data)
    data = data[data["mileage_miles"] >= 0]
    record_removal("Invalid mileage", before)

    # 4. Remove invalid years
    before = len(data)
    data = data[data["year"] > 0]
    record_removal("Invalid year", before)

    # 5. Remove duplicate VINs
    before = len(data)
    data = data.drop_duplicates(subset="vin", keep="first")
    record_removal("Duplicate VINs", before)

    # 6. Remove known suspicious VIN
    before = len(data)
    data = data[
        data["vin"] != "7SAYGDED4RF053836"
    ]
    record_removal("Known suspicious listing", before)

    # 7. Keep only modelling columns
    model_columns = [
        "make",
        "model",
        "year",
        "mileage_miles",
        "drivetrain_clean",
        "body_type",
        "cpo",
        "price_usd"
    ]

    data = data[model_columns].copy()

    print("DATA CLEANING SUMMARY")
    print("---------------------")
    print(f"Initial rows: {initial_rows:,}")
    print(f"Final rows:   {len(data):,}")
    print(f"Removed:      {initial_rows - len(data):,}")

    print("\nRemoval details:")
    print(pd.DataFrame(removal_log).to_string(index=False))

    return data
