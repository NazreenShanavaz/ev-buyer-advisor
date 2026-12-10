
from src.vehicle_validator import (
    validate_vehicle_model,
    validate_vehicle_trim,
    validate_vehicle_details,
)


def test_valid_vehicle_model():
    result = validate_vehicle_model("Volkswagen", "ID.4")

    assert result["valid"] is True
    assert result["matched_model"] == "ID.4"


def test_valid_vehicle_trim():
    result = validate_vehicle_trim(
        "Volkswagen", "ID.4", "Pro S"
    )

    assert result["valid"] is True
    assert result["matched_trim"] is not None


def test_invalid_vehicle_model():
    result = validate_vehicle_model(
        "Unknown", "Random EV"
    )

    assert result["valid"] is False
    assert result["matched_model"] is None


def test_missing_vehicle_trim():
    result = validate_vehicle_trim(
        "Tesla", "Model 3", None
    )

    assert result["valid"] is None
    assert result["matched_trim"] is None


def test_invalid_vehicle_trim():
    result = validate_vehicle_trim(
        "Volkswagen", "ID.4", "Nonexistent Trim"
    )

    assert result["valid"] is False
    assert result["matched_trim"] is None


def test_combined_vehicle_validation():
    vehicle = {
        "make": "Volkswagen",
        "model": "ID.4",
        "trim_clean": "Pro S"
    }

    result = validate_vehicle_details(vehicle)

    assert result["model"]["valid"] is True
    assert result["trim"]["valid"] is True
