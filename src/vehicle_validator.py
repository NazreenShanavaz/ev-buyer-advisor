import re
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ev_model_data_with_trim.parquet"
)



_REFERENCE_CACHE = None


def load_vehicle_reference():
    """Load and cache unique vehicle reference combinations."""

    global _REFERENCE_CACHE

    if _REFERENCE_CACHE is not None:
        return _REFERENCE_CACHE

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Vehicle reference dataset not found: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    reference = (
        df[["make", "model", "trim_clean"]]
        .dropna(subset=["make", "model"])
        .drop_duplicates()
        .reset_index(drop=True)
    )

    reference["make_normalized"] = reference["make"].apply(
        normalize_text
    )
    reference["model_normalized"] = reference["model"].apply(
        normalize_text
    )
    reference["trim_normalized"] = reference["trim_clean"].apply(
        normalize_text
    )

    _REFERENCE_CACHE = reference

    return _REFERENCE_CACHE



def normalize_text(value):
    """Normalize text for consistent vehicle matching."""

    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    if value in {"", "unknown", "none", "nan"}:
        return None

    return " ".join(value.split())


def validate_vehicle_model(make, model):

    reference = load_vehicle_reference()

    make_normalized = normalize_text(make)
    model_normalized = normalize_text(model)

    if not make_normalized or not model_normalized:
        return {
            "valid": False,
            "matched_model": None,
            "message": "Manufacturer or model is missing."
        }

    matches = reference[
        (reference["make_normalized"] == make_normalized)
        & (reference["model_normalized"] == model_normalized)
    ]

    if matches.empty:
        return {
            "valid": False,
            "matched_model": None,
            "message": "Model not found in the reference dataset."
        }

    return {
        "valid": True,
        "matched_model": matches.iloc[0]["model"],
        "message": "Model successfully matched."
    }


def resolve_model_from_listing(make, listing_text):
    """
    Find a model explicitly mentioned in the listing,
    using the vehicle reference dataset.

    Prefer the longest matching model name so that
    'Q8 e-tron Sportback' is not confused with 'Q8 e-tron'.

    Return None when no model can be identified.
    """

    make_normalized = normalize_text(make)

    if not make_normalized or not listing_text:
        return None

    reference = load_vehicle_reference()

    candidates = (
        reference[
            reference["make_normalized"] == make_normalized
        ]["model"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    listing_normalized = " ".join(
        str(listing_text).lower().split()
    )

    matches = []

    for candidate in candidates:
        candidate_normalized = normalize_text(candidate)

        if not candidate_normalized:
            continue

        pattern = (
            r"(?<!\w)"
            + re.escape(candidate_normalized)
            + r"(?!\w)"
        )

        if re.search(pattern, listing_normalized):
            matches.append(candidate)

    if not matches:
        return None

    # Prefer the longest explicit model name.
    matches.sort(
        key=lambda value: len(normalize_text(value)),
        reverse=True
    )

    longest_length = len(normalize_text(matches[0]))

    longest_matches = [
        value for value in matches
        if len(normalize_text(value)) == longest_length
    ]

    # Do not guess if equally specific matches remain.
    if len(longest_matches) != 1:
        return None

    return longest_matches[0]


def validate_vehicle_trim(make, model, trim):

    if not normalize_text(trim):
        return {
            "valid": None,
            "matched_trim": None,
            "message": "Trim was not provided."
        }

    reference = load_vehicle_reference()

    matches = reference[
        (reference["make_normalized"] == normalize_text(make))
        & (reference["model_normalized"] == normalize_text(model))
        & (reference["trim_normalized"] == normalize_text(trim))
    ]

    if matches.empty:
        return {
            "valid": False,
            "matched_trim": None,
            "message": "Trim not found for this model in the reference dataset."
        }

    return {
        "valid": True,
        "matched_trim": matches.iloc[0]["trim_clean"],
        "message": "Trim successfully matched."
    }


def validate_vehicle_details(vehicle_data):
    """
    Validate the extracted make, model and trim.
    Does not automatically replace extracted values.
    """

    model_result = validate_vehicle_model(
        vehicle_data.get("make"),
        vehicle_data.get("model")
    )

    if not model_result["valid"]:
        return {
            "model": model_result,
            "trim": {
                "valid": None,
                "matched_trim": None,
                "message": "Trim validation skipped because the model did not match."
            }
        }

    trim_result = validate_vehicle_trim(
        vehicle_data.get("make"),
        model_result["matched_model"],
        vehicle_data.get("trim_clean")
    )

    return {
        "model": model_result,
        "trim": trim_result
    }


def reconcile_model_and_trim(make, model, trim):
    """
    Reconcile model and trim when the LLM combines them
    or extracts a shortened model name.

    Corrections are made only when the dataset supports
    one unambiguous model-trim combination.
    """
    make_normalized = normalize_text(make)
    model_normalized = normalize_text(model)
    trim_normalized = normalize_text(trim)

    if not all([make_normalized, model_normalized, trim_normalized]):
        return None

    reference = load_vehicle_reference()

    candidates = reference[
        (reference["make_normalized"] == make_normalized)
        & (reference["trim_normalized"] == trim_normalized)
    ].copy()

    if candidates.empty:
        return None
        # Case 0: The extracted model is already an exact match.
    # Do not expand it into a longer model name.
    exact_model_matches = candidates[
        candidates["model_normalized"] == model_normalized
    ][["model", "trim_clean"]].drop_duplicates()

    if len(exact_model_matches) == 1:
        match = exact_model_matches.iloc[0]
        return {
            "model": match["model"],
            "trim_clean": match["trim_clean"]
        }
    candidates["combined_name"] = (
        candidates["model_normalized"]
        + " "
        + candidates["trim_normalized"]
    )

    # Case 1: The extracted model contains both model and trim.
    exact_matches = candidates[
        candidates["combined_name"] == model_normalized
    ][["model", "trim_clean"]].drop_duplicates()

    if len(exact_matches) == 1:
        match = exact_matches.iloc[0]
        return {
            "model": match["model"],
            "trim_clean": match["trim_clean"]
        }

    # Case 2: The extracted model is a shorter version
    # of the dataset model, such as "i4" instead of
    # "i4 Gran Coupe".
    prefix_matches = candidates[
        candidates["model_normalized"].str.startswith(
            model_normalized + " ",
            na=False
        )
    ][["model", "trim_clean"]].drop_duplicates()

    if len(prefix_matches) == 1:
        match = prefix_matches.iloc[0]
        return {
            "model": match["model"],
            "trim_clean": match["trim_clean"]
        }

    # Do not guess if there are multiple possible matches.
    return None
