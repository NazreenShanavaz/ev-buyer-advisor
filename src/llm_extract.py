
import json
import re
import requests
from .vehicle_validator import (
    validate_vehicle_details,
    reconcile_model_and_trim,
    resolve_model_from_listing
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def extract_vehicle_details(listing_text):

    prompt = f"""
You are an expert vehicle listing information extractor.

Extract vehicle information from the listing below.

Return these fields:
- year
- make
- model
- mileage_miles
- drivetrain_clean
- body_type
- cpo
- trim_clean

STRICT RULES:

1. year: Return a number or null.
2. mileage_miles: Return a number without commas or units, or null.
3. make: Extract only the vehicle manufacturer.
   Examples: Tesla, Volkswagen, Hyundai, Ford, BMW.

4. model: Extract the complete base vehicle model.
   Exclude the manufacturer's trim or variant.

   Examples:
   - Volkswagen ID.4 Pro S -> ID.4
   - Tesla Model 3 Long Range -> Model 3
   - Hyundai Kona Electric SEL -> Kona Electric
   - Ford Mustang Mach-E GT -> Mustang Mach-E
   - Porsche Taycan Turbo -> Taycan
   - Nissan Leaf SV Plus -> Leaf
   - BMW i4 eDrive35 -> i4

5. drivetrain_clean: Return one of:
   "All-wheel Drive", "Front-wheel Drive",
   "Rear-wheel Drive", "Four-wheel Drive", or null.

6. body_type: Return one of:
   "SUV", "Sedan", "Hatchback", "Truck",
   "Coupe", "Wagon", "Van", or null.

7. cpo: Return 1 ONLY if the listing explicitly says
   "certified pre-owned" or "CPO".
   Otherwise return 0.

8. trim_clean: Extract the manufacturer's explicitly
   mentioned trim or variant.

   Examples:
   - Volkswagen ID.4 Pro S -> Pro S
   - Tesla Model 3 Long Range -> Long Range
   - Hyundai Kona Electric SEL -> SEL
   - Ford Mustang Mach-E GT -> GT
   - Porsche Taycan Turbo -> Turbo
   - Nissan Leaf SV Plus -> SV Plus
   - BMW i4 eDrive35 -> eDrive35

   IMPORTANT:
   - Keep model and trim in separate fields.
   - Do not remove words that are genuinely part of the model name.
   - Do not invent a trim.
   - Do not use condition descriptions as trims.
   - Return null if the trim cannot be identified confidently.

9. Return only valid JSON. No Markdown.

Listing:
{listing_text}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"num_ctx": 2048}
        },
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    extracted_data = json.loads(result["response"])

    # Convert year to integer
    if extracted_data.get("year") is not None:
        extracted_data["year"] = int(extracted_data["year"])

    # Extract mileage directly from the original listing
    mileage_match = re.search(
        r"(\d{1,3}(?:,\d{3})+|\d+)\s*(?:miles|mi)\b",
        listing_text,
        re.IGNORECASE
    )

    if mileage_match:
        extracted_data["mileage_miles"] = int(
            mileage_match.group(1).replace(",", "")
        )
    elif extracted_data.get("mileage_miles") is not None:
        extracted_data["mileage_miles"] = int(
            float(extracted_data["mileage_miles"])
        )
        # Extract asking price from the original listing
    price_match = re.search(
        r"(?:asking\s+price|price)\s*[:\-]?\s*\$?\s*([\d,]+)|\$\s*([\d,]+)",
        listing_text,
        re.IGNORECASE
    )

    if price_match:
        price_value = price_match.group(1) or price_match.group(2)
        extracted_data["asking_price_usd"] = int(
            price_value.replace(",", "")
        )
    else:
        extracted_data["asking_price_usd"] = None
    # Validate CPO using the original listing
    listing_lower = listing_text.lower()

    # Detect explicit negative CPO statements first
    not_cpo = bool(
        re.search(
            r"\b(?:not|no|non|isn't|is\s+not)\s+"
            r"(?:a\s+)?(?:cpo|certified\s+pre[- ]owned)\b",
            listing_lower
        )
    )

    # Detect positive CPO statements
    has_cpo = bool(
        re.search(
            r"\bcertified\s+pre[- ]owned\b|\bcpo\b",
            listing_lower
        )
    )

    if not_cpo:
        extracted_data["cpo"] = 0
    else:
        extracted_data["cpo"] = int(has_cpo)

    # Standardize drivetrain values
    drivetrain_mapping = {
        "awd": "All-wheel Drive",
        "all-wheel drive": "All-wheel Drive",
        "4wd": "Four-wheel Drive",
        "4x4": "Four-wheel Drive",
        "four-wheel drive": "Four-wheel Drive",
        "fwd": "Front-wheel Drive",
        "front-wheel drive": "Front-wheel Drive",
        "rwd": "Rear-wheel Drive",
        "rear-wheel drive": "Rear-wheel Drive"
    }

    # First, extract drivetrain directly from listing text
    drivetrain_patterns = [
        (r"\b(?:awd|all[- ]wheel drive)\b", "All-wheel Drive"),
        (r"\b(?:4wd|4x4|four[- ]wheel drive)\b", "Four-wheel Drive"),
        (r"\b(?:fwd|front[- ]wheel drive)\b", "Front-wheel Drive"),
        (r"\b(?:rwd|rear[- ]wheel drive)\b", "Rear-wheel Drive")
    ]

    drivetrain_found = None

    for pattern, drivetrain_value in drivetrain_patterns:
        if re.search(pattern, listing_text, re.IGNORECASE):
            drivetrain_found = drivetrain_value
            break

    if drivetrain_found:
        extracted_data["drivetrain_clean"] = drivetrain_found
    else:
        # Use the LLM result as a fallback
        drivetrain = extracted_data.get("drivetrain_clean")

        if isinstance(drivetrain, str):
            extracted_data["drivetrain_clean"] = drivetrain_mapping.get(
                drivetrain.strip().lower()
            )
        else:
            extracted_data["drivetrain_clean"] = None

    # Standardize body type values
    body_type_mapping = {
        "suv": "SUV",
        "sedan": "Sedan",
        "hatchback": "Hatchback",
        "truck": "Truck",
        "coupe": "Coupe",
        "wagon": "Wagon",
        "van": "Van"
    }

    body_type_found = None

    body_type_patterns = [
        (r"\bsuv\b", "SUV"),
        (r"\bsedan\b", "Sedan"),
        (r"\bhatchback\b", "Hatchback"),
        (r"\btruck\b", "Truck"),
        (r"\bcoupe\b", "Coupe"),
        (r"\bwagon\b", "Wagon"),
        (r"\bvan\b", "Van")
    ]

    for pattern, body_type_value in body_type_patterns:
        if re.search(pattern, listing_text, re.IGNORECASE):
            body_type_found = body_type_value
            break

    if body_type_found:
        extracted_data["body_type"] = body_type_found
    else:
        body_type = extracted_data.get("body_type")

        if isinstance(body_type, str):
            extracted_data["body_type"] = body_type_mapping.get(
                body_type.strip().lower()
            )
        else:
            extracted_data["body_type"] = None

    # Normalize make and model

    make = str(extracted_data.get("make") or "").strip().lower()
    model = str(extracted_data.get("model") or "").strip()

    # Correct Tesla Model 3 Long Range model/trim separation
    is_tesla_model_3_long_range = (
        make == "tesla"
        and bool(
            re.search(
                r"\bmodel\s*3\s+long\s+range\b",
                listing_text,
                re.IGNORECASE
            )
        )
    )

    if is_tesla_model_3_long_range:
        extracted_data["model"] = "Model 3"

        if not extracted_data.get("trim_clean"):
            extracted_data["trim_clean"] = "Long Range"
    
    # Correct Hyundai Kona Electric model/trim separation
    if make == "hyundai" and "kona electric" in listing_text.lower():
        extracted_data["model"] = "Kona Electric"

        if re.search(r"\bSEL\b", listing_text, re.IGNORECASE):
            extracted_data["trim_clean"] = "SEL"
    # Correct Tesla Model 3 body type
    if (
            str(extracted_data.get("make") or "").strip().lower() == "tesla"
            and str(extracted_data.get("model") or "").strip().lower() == "model 3"
        ):
            extracted_data["body_type"] = "Sedan"

    # Remove invalid trim descriptions
    invalid_trims = [
        "excellent condition",
        "good condition",
        "like new",
        "great condition",
        "perfect condition",
        "well maintained",
        "not specified",
        "unknown"
    ]

    trim = extracted_data.get("trim_clean")

    if isinstance(trim, str):
        trim = trim.strip()

        if trim.lower() in invalid_trims or not trim:
            extracted_data["trim_clean"] = None
        else:
            extracted_data["trim_clean"] = trim

        # Resolve model using the original listing text
    listing_model = resolve_model_from_listing(
        extracted_data.get("make"),
        listing_text
    )

    if listing_model is not None:
        extracted_data["model"] = listing_model
    # Reconcile model and trim if the LLM combined them
    reconciliation = reconcile_model_and_trim(
        extracted_data.get("make"),
        extracted_data.get("model"),
        extracted_data.get("trim_clean")
    )

    if reconciliation is not None:
        extracted_data["model"] = reconciliation["model"]

    # Validate the reconciled vehicle details
    validation_result = validate_vehicle_details(extracted_data)

    # Preserve validation results
    extracted_data["reference_validation"] = validation_result

    return extracted_data
