
from src.vehicle_validator import (
    validate_vehicle_model,
    validate_vehicle_trim,
    validate_vehicle_details,
    reconcile_model_and_trim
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

def test_audi_q8_e_tron_model_is_not_expanded():
    result = reconcile_model_and_trim(
        "Audi",
        "Q8 e-tron",
        "Premium Plus"
    )

    assert result is not None
    assert result["model"] == "Q8 e-tron"


def test_audi_q8_e_tron_sportback_remains_unchanged():
    result = reconcile_model_and_trim(
        "Audi",
        "Q8 e-tron Sportback",
        "Premium Plus"
    )

    assert result is not None
    assert result["model"] == "Q8 e-tron Sportback"

import pytest
from src.pipeline import prepare_input


def test_missing_mileage_is_rejected():
    vehicle_data = {
        "year": 2023,
        "mileage_miles": None,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    with pytest.raises(ValueError, match="mileage_miles"):
        prepare_input(vehicle_data)


def test_missing_year_is_rejected():
    vehicle_data = {
        "year": None,
        "mileage_miles": 32000,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    with pytest.raises(ValueError, match="year"):
        prepare_input(vehicle_data)


def test_valid_vehicle_details_are_accepted():
    vehicle_data = {
        "year": 2023,
        "mileage_miles": 32000,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    result = prepare_input(vehicle_data)

    assert result.shape == (1, 8)
    assert result["mileage_miles"].iloc[0] == 32000


def test_negative_mileage_is_rejected():
    vehicle_data = {
        "year": 2023,
        "mileage_miles": -500,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    with pytest.raises(ValueError, match="negative"):
        prepare_input(vehicle_data)


def test_non_numeric_mileage_is_rejected():
    vehicle_data = {
        "year": 2023,
        "mileage_miles": "unknown",
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    with pytest.raises(ValueError, match="Mileage"):
        prepare_input(vehicle_data)


def test_zero_mileage_is_accepted():
    vehicle_data = {
        "year": 2026,
        "mileage_miles": 0,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    result = prepare_input(vehicle_data)

    assert result["mileage_miles"].iloc[0] == 0


def test_invalid_old_vehicle_year_is_rejected():
    vehicle_data = {
        "year": 1800,
        "mileage_miles": 32000,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    with pytest.raises(ValueError, match="Vehicle year"):
        prepare_input(vehicle_data)


def test_invalid_future_vehicle_year_is_rejected():
    vehicle_data = {
        "year": 2050,
        "mileage_miles": 32000,
        "make": "Tesla",
        "model": "Model 3",
        "drivetrain_clean": "All-wheel Drive",
        "body_type": "Sedan",
        "cpo": 0,
        "trim_clean": "Long Range"
    }

    with pytest.raises(ValueError, match="Vehicle year"):
        prepare_input(vehicle_data)
