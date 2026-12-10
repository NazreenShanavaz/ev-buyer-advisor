
from src.llm_extract import extract_vehicle_details


def test_audi_listing_extraction():
    listing = """
    2024 Audi Q8 e-tron Premium Plus,
    14,000 miles, AWD, electric SUV.
    """

    result = extract_vehicle_details(listing)

    assert result["year"] == 2024
    assert result["make"] == "Audi"
    assert result["model"] == "Q8 e-tron"
    assert result["mileage_miles"] == 14000
    assert result["drivetrain_clean"] == "All-wheel Drive"
    assert result["body_type"] == "SUV"
    assert result["cpo"] == 0


def test_tesla_listing_extraction():
    listing = """
    2022 Tesla Model 3 Long Range,
    45,500 miles, Dual motor AWD,
    excellent condition.
    """

    result = extract_vehicle_details(listing)

    assert result["year"] == 2022
    assert result["make"] == "Tesla"
    assert result["model"] == "Model 3"
    assert result["mileage_miles"] == 45500
    assert result["drivetrain_clean"] == "All-wheel Drive"
    assert result["body_type"] == "Sedan"
    assert result["cpo"] == 0
    assert result["trim_clean"] == "Long Range"


def test_hyundai_cpo_extraction():
    listing = """
    2023 Hyundai Kona Electric SEL,
    certified pre-owned, 18,500 miles,
    FWD electric SUV.
    """

    result = extract_vehicle_details(listing)

    assert result["year"] == 2023
    assert result["make"] == "Hyundai"
    assert result["model"] == "Kona Electric"
    assert result["mileage_miles"] == 18500
    assert result["drivetrain_clean"] == "Front-wheel Drive"
    assert result["body_type"] == "SUV"
    assert result["cpo"] == 1


def test_not_cpo_listing():
    listing = """
    2023 Hyundai Kona Electric SEL,
    not CPO, 18,500 miles, FWD electric SUV.
    """

    result = extract_vehicle_details(listing)

    assert result["cpo"] == 0


def test_not_certified_pre_owned_listing():
    listing = """
    2023 Hyundai Kona Electric SEL,
    not certified pre-owned, 18,500 miles.
    """

    result = extract_vehicle_details(listing)

    assert result["cpo"] == 0


def test_no_cpo_listing():
    listing = """
    2023 Hyundai Kona Electric SEL,
    no CPO, 18,500 miles.
    """

    result = extract_vehicle_details(listing)

    assert result["cpo"] == 0
