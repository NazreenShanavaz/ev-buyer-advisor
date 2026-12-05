
import re
from unittest import result

import requests
import json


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
3. make and model: Extract only explicitly mentioned information.
4. drivetrain_clean: Return one of:
   "All-wheel Drive", "Front-wheel Drive",
   "Rear-wheel Drive", "Four-wheel Drive", or null.
5. body_type: Return one of:
   "SUV", "Sedan", "Hatchback", "Truck",
   "Coupe", "Wagon", "Van", or null.
6. cpo: Return 1 ONLY if the listing explicitly says
   "certified pre-owned" or "CPO".
   Otherwise return 0.
7. trim_clean: Return only an explicitly mentioned
   manufacturer trim or variant.
   Never use condition descriptions such as
   "excellent condition" as a trim.
   Return null if unknown.
8. Never guess or invent missing information.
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
            "format": "json"
        },
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    
    extracted_data = json.loads(result["response"])

# Validate CPO using the original listing
    listing_lower = listing_text.lower()

    cpo_phrases = [
        "certified pre-owned",
        "certified pre owned",
        "cpo"
    ]

    import re

    has_cpo = any(
        re.search(r"\b" + re.escape(phrase) + r"\b", listing_lower)
        for phrase in cpo_phrases
    )

    extracted_data["cpo"] = int(has_cpo)

# Remove condition descriptions incorrectly extracted as trims
    invalid_trims = [
        "excellent condition",
        "good condition",
        "like new",
        "great condition",
        "perfect condition",
        "well maintained"
    ]

    trim = extracted_data.get("trim_clean")

    if trim and trim.lower().strip() in invalid_trims:
        extracted_data["trim_clean"] = None

    return extracted_data

