
from pathlib import Path
import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ev_price_random_forest.joblib"

CALIBRATION_PATH = (
    BASE_DIR / "models" / "group_conformal_calibration.joblib"
)


def load_model():
    """Load the trained EV price prediction pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def load_calibration():
    """Load Group Conformal calibration settings."""

    if not CALIBRATION_PATH.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {CALIBRATION_PATH}"
        )

    return joblib.load(CALIBRATION_PATH)


def prepare_input(vehicle_data):
    """Convert vehicle details into model input format."""

    model = load_model()

    required_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in required_features
        if feature not in vehicle_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing vehicle features: {missing_features}"
        )

    input_df = pd.DataFrame(
        [vehicle_data],
        columns=required_features
    )

    return input_df


def predict_price(vehicle_data):
    """Return the predicted EV price."""

    model = load_model()
    input_df = prepare_input(vehicle_data)

    predicted_price = model.predict(input_df)[0]

    return float(predicted_price)


def predict_valuation(vehicle_data):
    """
    Return predicted price and Group Conformal interval.
    """

    model = load_model()
    calibration = load_calibration()

    input_df = prepare_input(vehicle_data)

    # Predict vehicle price
    predicted_price = float(model.predict(input_df)[0])

    # Assign group using predicted price
    price_group = pd.cut(
        [predicted_price],
        bins=calibration["price_bins"],
        labels=calibration["price_labels"]
    )[0]

    if pd.isna(price_group):
        raise ValueError(
            "Predicted price could not be assigned to a calibration group."
        )

    # Get group-specific calibration margin
    margin = float(
        calibration["group_quantiles"][str(price_group)]
    )

    # Construct prediction interval
    lower_bound = max(predicted_price - margin, 0)
    upper_bound = predicted_price + margin

    return {
        "predicted_price": predicted_price,
        "price_group": str(price_group),
        "calibration_margin": margin,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound
    }
