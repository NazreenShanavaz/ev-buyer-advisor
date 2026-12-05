
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "ev_price_random_forest.joblib"


def load_model():
    """Load the saved EV price prediction pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def explain_price(vehicle_data, top_n=10):
    """
    Explain an EV price prediction using SHAP.

    Returns the predicted price, baseline price,
    and feature contributions.
    """

    # Load trained pipeline
    model = load_model()

    # Validate input features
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

    # Separate preprocessing and Random Forest
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    # Transform input
    transformed_input = preprocessor.transform(input_df)

    if hasattr(transformed_input, "toarray"):
        transformed_input = transformed_input.toarray()

    transformed_input = np.asarray(
        transformed_input,
        dtype=np.float32
    )

    # Get encoded feature names
    feature_names = preprocessor.get_feature_names_out()

    # Calculate SHAP values
    explainer = shap.TreeExplainer(regressor)
    shap_values = explainer.shap_values(transformed_input)

    contributions = np.asarray(shap_values)[0]

    # Build detailed contribution table
    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": contributions
    })

    # Map encoded features to original input columns
    original_features = list(model.feature_names_in_)

    def get_feature_group(encoded_feature):
        for column in original_features:

            if encoded_feature.startswith(f"num__{column}"):
                return column

            if encoded_feature.startswith(f"cat__{column}_"):
                return column

        return encoded_feature

    explanation_df["feature_group"] = (
        explanation_df["feature"].apply(get_feature_group)
    )

    # Calculate absolute impact
    explanation_df["absolute_impact"] = (
        explanation_df["shap_value"].abs()
    )

    # Sort detailed contributions
    explanation_df = explanation_df.sort_values(
        by="absolute_impact",
        ascending=False
    )

    # Aggregate SHAP contributions by original feature
    grouped_explanation = (
        explanation_df
        .groupby("feature_group")["shap_value"]
        .sum()
        .reset_index()
    )

    # Make feature names readable
    feature_labels = {
        "year": "Vehicle Year",
        "mileage_miles": "Mileage",
        "make": "Manufacturer",
        "model": "Model",
        "drivetrain_clean": "Drivetrain",
        "body_type": "Body Type",
        "cpo": "Certified Pre-Owned",
        "trim_clean": "Trim"
    }

    grouped_explanation["feature_group"] = (
        grouped_explanation["feature_group"].map(feature_labels)
    )

    grouped_explanation["absolute_impact"] = (
        grouped_explanation["shap_value"].abs()
    )

    grouped_explanation = grouped_explanation.sort_values(
        by="absolute_impact",
        ascending=False
    )

    # Round values for presentation
    grouped_explanation["shap_value"] = (
        grouped_explanation["shap_value"].round(2)
    )

    grouped_explanation["absolute_impact"] = (
        grouped_explanation["absolute_impact"].round(2)
    )

    # Get baseline and prediction
    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    predicted_price = float(
        model.predict(input_df)[0]
    )

    # Return explanation results
    return {
        "predicted_price": predicted_price,
        "base_value": base_value,
        "contributions": explanation_df.head(top_n).reset_index(drop=True),
        "grouped_contributions": grouped_explanation.reset_index(drop=True)
    }



def generate_buyer_explanation(grouped_contributions):
    """
    Convert grouped SHAP contributions into
    buyer-friendly explanations.
    """

    descriptions = {
        "Manufacturer": "Manufacturer",
        "Drivetrain": "Drivetrain",
        "Mileage": "Recorded mileage",
        "Trim": "Vehicle trim",
        "Body Type": "Body type",
        "Vehicle Year": "Vehicle year",
        "Model": "Vehicle model",
        "Certified Pre-Owned": "CPO status"
    }

    buyer_explanations = []

    for _, row in grouped_contributions.iterrows():

        feature = row["feature_group"]
        contribution = row["shap_value"]

        direction = (
            "positive"
            if contribution > 0
            else "negative"
        )

        movement = (
            "pushes the estimate above"
            if contribution > 0
            else "pulls the estimate below"
        )

        description = descriptions.get(feature, feature)

        buyer_explanations.append({
            "feature": feature,
            "contribution": round(contribution, 2),
            "impact": direction,
            "explanation": (
                f"The {description.lower()} has a {direction} "
                f"contribution of ${abs(contribution):,.2f}. "
                f"It {movement} the model's baseline."
            )
        })

    return pd.DataFrame(buyer_explanations)
