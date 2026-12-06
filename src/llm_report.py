
import requests
from .pipeline import generate_negotiation_strategy

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def generate_negotiation_report(evaluation_result):

    vehicle = evaluation_result["vehicle_details"]
    explanation = evaluation_result["explanation"]
    buyer_explanation = explanation["buyer_explanation"]
    negotiation_strategy = generate_negotiation_strategy(evaluation_result)

    prompt = f"""
You are a professional used electric vehicle buying advisor.

Your task is to explain the supplied valuation results and
prepare a practical negotiation report.

You MUST follow the supplied data exactly.

VEHICLE DETAILS:
{vehicle}

VALUATION RESULTS:
Asking price: ${evaluation_result["asking_price"]:,.2f}
Predicted price: ${evaluation_result["predicted_price"]:,.2f}
Lower bound: ${evaluation_result["lower_bound"]:,.2f}
Upper bound: ${evaluation_result["upper_bound"]:,.2f}
Price difference: ${evaluation_result["price_difference"]:,.2f}
Official verdict: {evaluation_result["verdict"]}
Official message: {evaluation_result["message"]}
NEGOTIATION STRATEGY:
{negotiation_strategy["strategy"]}
SHAP EXPLANATIONS:
{buyer_explanation.to_string(index=False)}

STRICT RULES:
1. Never change the supplied prices or verdict.
2. Never invent a different fair price.
3. Never invent vehicle history, accident records, battery
   health, maintenance records or market conditions.
4. CPO = 0 means the vehicle is not marked as certified
   pre-owned. It does NOT mean accident-free.
5. Never invent or change SHAP contributions.
6. Do not interpret positive mileage contributions as proof
   that higher mileage increases real-world value.
7. Do not suggest arbitrary negotiation prices.
8. If information is unavailable, say it is unknown.
9. Treat the prediction interval as model uncertainty,
   not a guarantee of market value.
10. Use the official verdict exactly as supplied.
11. SHAP values describe how features influence the model's
    prediction relative to its baseline. They do not establish
    real-world causation or vehicle quality.

12. Never describe positive mileage contributions as evidence
    that higher mileage increases vehicle value.

13. Keep the vehicle model and trim separate. For example,
    Model = Model 3 and Trim = Long Range.

14. Never claim that the vehicle has been inspected or that
    maintenance records, accident history or battery health
    have been verified.

15. The suggested seller message must be written from the
    BUYER's perspective, addressing the SELLER.

16. Do not claim to accept the asking price or make an offer
    unless the supplied negotiation strategy explicitly
    recommends doing so.

17. Do not invent an offer amount or negotiation discount.

18. Use only facts supplied in the vehicle details,
    valuation results and SHAP explanations.

REPORT FORMAT:

1. Vehicle Summary
2. Price Assessment
3. Factors Influencing the Prediction
4. Negotiation Strategy
5. Suggested Message to Seller
6. Final Buyer Recommendation
SELLER MESSAGE REQUIREMENTS:

- Address the seller politely.
- Introduce yourself as a potential buyer.
- Mention the vehicle and asking price accurately.
- Express interest without claiming the vehicle has
  been inspected.
- Ask whether service records, accident history and
  battery health information are available.
- If appropriate, request an opportunity to inspect
  and test-drive the vehicle.
- Do not invent an offer amount.
- Keep the message natural and concise.

Keep the report clear, realistic, concise and useful.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    return result["response"]
