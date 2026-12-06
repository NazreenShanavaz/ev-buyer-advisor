
import json
import re
import requests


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
3. make: Extract the vehicle manufacturer only.
4. model: Extract the base vehicle model only.
   Do NOT include the trim or variant in the model.
   Example:
   Listing: "2024 Audi Q8 e-tron Premium Plus"
   make = "Audi"
   model = "Q8 e-tron"
   trim_clean = "Premium Plus"

5. drivetrain_clean: Return one of:
   "All-wheel Drive", "Front-wheel Drive",
   "Rear-wheel Drive", "Four-wheel Drive", or null.

6. body_type: Return one of:
   "SUV", "Sedan", "Hatchback", "Truck",
   "Coupe", "Wagon", "Van", or null.

7. cpo: Return 1 ONLY if the listing explicitly says
   "certified pre-owned" or "CPO".
   Otherwise return 0.

8. trim_clean: Extract only the manufacturer's
   explicitly mentioned trim or variant.
   Never include the trim in the model field.
   Never use condition descriptions as trims.
   Return null if unknown.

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

    has_cpo = bool(
        re.search(
            r"\bcertified\s+pre[- ]owned\b|\bcpo\b",
            listing_lower
        )
    )

    extracted_data["cpo"] = int(has_cpo)
    # Standardize drivetrain values
    drivetrain_mapping = {
        "awd": "All-wheel Drive",
        "all-wheel drive": "All-wheel Drive",
        "4wd": "Four-wheel Drive",
        "four-wheel drive": "Four-wheel Drive",
        "fwd": "Front-wheel Drive",
        "front-wheel drive": "Front-wheel Drive",
        "rwd": "Rear-wheel Drive",
        "rear-wheel drive": "Rear-wheel Drive"
    }

    drivetrain = extracted_data.get("drivetrain_clean")

    if drivetrain:
        extracted_data["drivetrain_clean"] = drivetrain_mapping.get(
            drivetrain.strip().lower(),
            None
        )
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

    return extracted_data
