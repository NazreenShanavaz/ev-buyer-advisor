
from pathlib import Path
import joblib
import pandas as pd
import math
from .llm_extract import extract_vehicle_details
from .explain import explain_price, generate_buyer_explanation


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ev_price_random_forest.joblib"

CALIBRATION_PATH = (
    BASE_DIR / "models" / "group_conformal_calibration.joblib"
)
SUPPORT_PATH = BASE_DIR / "models" / "vehicle_support_counts.joblib"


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

def load_vehicle_support():
    if not SUPPORT_PATH.exists():
        raise FileNotFoundError(
            f"Vehicle support file not found: {SUPPORT_PATH}"
        )

    return joblib.load(SUPPORT_PATH)


def assess_vehicle_support(vehicle_data):
    support = load_vehicle_support()

    make = str(vehicle_data.get("make", "")).strip()
    model = str(vehicle_data.get("model", "")).strip()
    trim = vehicle_data.get("trim_clean")

    # Treat missing or blank trims as unknown
    if pd.isna(trim) or not str(trim).strip():
        trim = None
    else:
        trim = str(trim).strip()

    # Case-insensitive manufacturer count
    make_count = next(
        (
            count for name, count in support["make_counts"].items()
            if str(name).lower() == make.lower()
        ),
        0
    )

    # Case-insensitive model count
    model_count = next(
        (
            count for (brand, vehicle_model), count
            in support["model_counts"].items()
            if str(brand).lower() == make.lower()
            and str(vehicle_model).lower() == model.lower()
        ),
        0
    )

    # Case-insensitive trim count
    trim_count = 0

    if trim is not None:
        trim_count = next(
            (
                count for (brand, vehicle_model, vehicle_trim), count
                in support["trim_counts"].items()
                if str(brand).lower() == make.lower()
                and str(vehicle_model).lower() == model.lower()
                and str(vehicle_trim).lower() == trim.lower()
            ),
            0
        )

    # Determine support status
    if make_count == 0:
        status = "unsupported_manufacturer"
        message = (
            f"{make} was not represented in the model's training data. "
            "The price estimate may be unreliable."
        )

    elif model_count == 0:
        status = "unsupported_model"
        message = (
            f"{make} {model} was not represented in the training data. "
            "The price estimate may be unreliable."
        )

    elif trim is not None and trim_count == 0:
        status = "unsupported_trim"
        message = (
            f"The {make} {model} {trim} trim was not found in the training data. "
            "The model has examples of this vehicle model, but not this specific trim."
        )

    else:
        # Use trim count when available; otherwise use model count
        relevant_count = trim_count if trim is not None else model_count

        if relevant_count < 10:
            status = "very_limited"
            message = (
                f"Only {relevant_count} training examples support this "
                "vehicle configuration. Treat the estimate with caution."
            )

        elif relevant_count < 30:
            status = "limited"
            message = (
                f"This vehicle configuration has {relevant_count} training "
                "examples. The estimate has limited supporting data."
            )

        else:
            status = "supported"
            if trim is not None:
                message = (
                    f"The {make} {model} {trim} trim has "
                    f"{trim_count} training examples."
                )
            else:
                message = (
                    f"The {make} {model} model has {model_count} training "
                    "examples. No specific trim was provided."
                )

    return {
        "status": status,
        "make_training_count": int(make_count),
        "model_training_count": int(model_count),
        "trim_training_count": int(trim_count),
        "message": message
    }

def prepare_input(vehicle_data):
    """
    Validate vehicle details and convert them
    into the model input format.
    """

    model = load_model()
    required_features = list(model.feature_names_in_)

    # Check required feature keys
    missing_features = [
        feature for feature in required_features
        if feature not in vehicle_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing vehicle features: {missing_features}"
        )

    # Essential fields
    essential_fields = [
        "year",
        "mileage_miles",
        "make",
        "model"
    ]

    missing_values = []

    for field in essential_fields:
        value = vehicle_data.get(field)

        if value is None or pd.isna(value) or (
            isinstance(value, str) and not value.strip()
        ):
            missing_values.append(field)

    if missing_values:
        raise ValueError(
            "Missing essential vehicle information: "
            + ", ".join(missing_values)
            + ". Please provide these details before requesting a valuation."
        )

    # Work with a copy so the original data is not modified
    validated_data = vehicle_data.copy()

    # Validate year
    try:
        year = float(validated_data["year"])
    except (TypeError, ValueError):
        raise ValueError("Vehicle year must be a valid number.")

    if not math.isfinite(year) or not year.is_integer():
        raise ValueError("Vehicle year must be a valid whole number.")

    current_year = pd.Timestamp.now().year

    if year < 2010 or year > current_year + 1:
        raise ValueError(
            f"Vehicle year must be between 2010 and {current_year + 1}."
        )

    validated_data["year"] = int(year)

    # Validate mileage
    try:
        mileage = float(validated_data["mileage_miles"])
    except (TypeError, ValueError):
        raise ValueError("Mileage must be a valid number.")

    if not math.isfinite(mileage):
        raise ValueError("Mileage must be a finite number.")

    if mileage < 0:
        raise ValueError("Mileage cannot be negative.")

    validated_data["mileage_miles"] = mileage

    # Create model input
    input_df = pd.DataFrame(
        [validated_data],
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
def predict_from_listing(listing_text):
    """
    Extract vehicle details from listing text
    and return the predicted valuation.
    """

    # Extract vehicle information using the local LLM
    vehicle_data = extract_vehicle_details(listing_text)

    # Predict price and conformal interval
    valuation = predict_valuation(vehicle_data)

    return {
        "vehicle_details": vehicle_data,
        **valuation
    }


def evaluate_listing(vehicle_data, asking_price):
    """
    Compare seller asking price against the predicted
    price and Group Conformal prediction interval.
    """

    valuation = predict_valuation(vehicle_data)

    lower_bound = valuation["lower_bound"]
    upper_bound = valuation["upper_bound"]

    if asking_price < lower_bound:
        verdict = "Potential Deal"
        message = "The asking price is below the estimated prediction interval."

    elif asking_price <= upper_bound:
        verdict = "Fair Price"
        message = "The asking price falls within the estimated prediction interval."

    else:
        verdict = "Overpriced"
        message = "The asking price is above the estimated prediction interval."

    price_difference = asking_price - valuation["predicted_price"]

    return {
        **valuation,
        "asking_price": float(asking_price),
        "price_difference": float(price_difference),
        "verdict": verdict,
        "message": message
    }


def evaluate_listing_text(listing_text):

    # 1. Extract vehicle information
    vehicle_data = extract_vehicle_details(listing_text)
    vehicle_support = assess_vehicle_support(vehicle_data)

    asking_price = vehicle_data.get("asking_price_usd")

    if asking_price is None:
        raise ValueError(
            "Asking price not found. Please include the listing price."
        )

    # 2. Evaluate asking price
    evaluation = evaluate_listing(vehicle_data, asking_price)

    # 3. Generate SHAP explanation
    explanation = explain_listing(vehicle_data)

    # 4. Find similar historical EV listings
    similar_cars = find_similar_cars(vehicle_data)

    # 5. Generate what-if analysis
    what_if_analysis = generate_what_if_analysis(vehicle_data)

    # 6. Generate negotiation strategy
    negotiation = generate_negotiation_strategy(evaluation)

    return {
        "vehicle_details": vehicle_data,
        "vehicle_support": vehicle_support,
        **evaluation,
        "explanation": explanation,
        "similar_cars": similar_cars,
        "what_if_analysis": what_if_analysis,
        "negotiation": negotiation
    }

def explain_listing(vehicle_data):
    shap_result = explain_price(vehicle_data)

    buyer_explanation = generate_buyer_explanation(
        shap_result["grouped_contributions"]
    )

    return {
        "predicted_price": shap_result["predicted_price"],
        "base_value": shap_result["base_value"],
        "contributions": shap_result["contributions"],
        "grouped_contributions": shap_result["grouped_contributions"],
        "buyer_explanation": buyer_explanation
    }


def generate_negotiation_strategy(evaluation_result):

    verdict = evaluation_result["verdict"]

    asking_price = evaluation_result["asking_price"]
    predicted_price = evaluation_result["predicted_price"]

    lower_bound = evaluation_result["lower_bound"]
    upper_bound = evaluation_result["upper_bound"]

    if verdict == "Potential Deal":
        strategy = (
            "The asking price is below the estimated prediction "
            "interval. This may represent an attractive opportunity. "
            "Verify battery health, accident history, service records "
            "and vehicle condition before making a decision."
        )

    elif verdict == "Fair Price":
        strategy = (
            "The asking price falls within the estimated prediction "
            "interval. Consider negotiating based on inspection "
            "findings, maintenance requirements and vehicle history."
        )

    else:
        strategy = (
            "The asking price exceeds the estimated prediction "
            "interval. Use the valuation results as a starting point "
            "for discussing a lower price with the seller."
        )

    return {
        "strategy": strategy,
        "asking_price": asking_price,
        "predicted_price": predicted_price,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "verdict": verdict
    }



def generate_what_if_analysis(vehicle_data):

    # Original vehicle valuation
    base_result = predict_valuation(vehicle_data)
    base_price = base_result["predicted_price"]

    scenarios = []

    # Define the four scenarios
    scenario_configs = [
        {
            "name": "10,000 fewer miles",
            "changes": {"mileage_miles": max(
                0, vehicle_data["mileage_miles"] - 10000
            )}
        },
        {
            "name": "10,000 additional miles",
            "changes": {
                "mileage_miles": vehicle_data["mileage_miles"] + 10000
            }
        },
        {
            "name": "20,000 additional miles",
            "changes": {
                "mileage_miles": vehicle_data["mileage_miles"] + 20000
            }
        },
        {
            "name": "One year newer",
            "changes": {"year": vehicle_data["year"] + 1}
        }
    ]

    # Evaluate each scenario
    for config in scenario_configs:

        scenario_vehicle = vehicle_data.copy()
        scenario_vehicle.update(config["changes"])

        result = predict_valuation(scenario_vehicle)

        scenario_price = result["predicted_price"]
        price_change = scenario_price - base_price

        scenarios.append({
            "scenario": config["name"],
            "predicted_price": scenario_price,
            "price_change": price_change,
            "lower_bound": result["lower_bound"],
            "upper_bound": result["upper_bound"]
        })

    return {
        "original_price": base_price,
        "scenarios": scenarios,
        "note": (
            "Each scenario changes one vehicle feature while keeping "
            "all other details constant. These are model-based estimates, "
            "not guaranteed market price changes. The Random Forest model "
            "does not enforce strictly monotonic relationships, so small "
            "prediction fluctuations may occur between scenarios."
    )
    }



def find_similar_cars(vehicle_data, top_n=5):

    data_path = BASE_DIR / "data" / "processed" / "ev_model_data_with_trim.parquet"
    df = pd.read_parquet(data_path)

    make = vehicle_data["make"]
    model = vehicle_data["model"]
    year = vehicle_data["year"]
    mileage = vehicle_data["mileage_miles"]

    trim = vehicle_data.get("trim_clean")
    drivetrain = vehicle_data.get("drivetrain_clean")

    # Same make and model, nearby year and mileage
    similar = df[
        (df["make"].str.lower() == make.lower()) &
        (df["model"].str.lower() == model.lower()) &
        (df["year"].between(year - 2, year + 2)) &
        (df["mileage_miles"].between(
            max(0, mileage - 20000),
            mileage + 20000
        ))
    ].copy()

    similar = similar.dropna(subset=["price_usd"])

    if similar.empty:
        return []

    # Calculate differences
    similar["year_difference"] = (
        similar["year"] - year
    ).abs()

    similar["mileage_difference"] = (
        similar["mileage_miles"] - mileage
    ).abs()

    # Prioritize matching trim and drivetrain
    similar["trim_match"] = (
        similar["trim_clean"].str.lower() == str(trim).lower()
    )

    similar["drivetrain_match"] = (
        similar["drivetrain_clean"].str.lower()
        == str(drivetrain).lower()
    )

    # Sort exact matches first
    similar = similar.sort_values(
        ["trim_match", "drivetrain_match",
         "year_difference", "mileage_difference"],
        ascending=[False, False, True, True]
    )

    columns = [
        "make", "model", "year", "trim_clean",
        "drivetrain_clean", "mileage_miles", "price_usd"
    ]

    selected = similar[columns].head(top_n)

    return {
        "count": len(selected),
        "median_price": float(selected["price_usd"].median()),
        "lowest_price": float(selected["price_usd"].min()),
        "highest_price": float(selected["price_usd"].max()),
        "listings": selected.to_dict(orient="records")
    }
    
