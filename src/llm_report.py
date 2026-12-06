
import requests
from .pipeline import generate_negotiation_strategy

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def generate_negotiation_report(evaluation_result):

    vehicle = evaluation_result["vehicle_details"]
    explanation = evaluation_result["explanation"]
    buyer_explanation = explanation["buyer_explanation"]

    positive_factors = buyer_explanation[
        buyer_explanation["contribution"] > 0
    ]

    negative_factors = buyer_explanation[
        buyer_explanation["contribution"] < 0
    ]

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
POSITIVE SHAP CONTRIBUTIONS:
{positive_factors.to_string(index=False)}

NEGATIVE SHAP CONTRIBUTIONS:
{negative_factors.to_string(index=False)}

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

19. Never describe a vehicle feature as good, bad, premium,
    high-performance or desirable unless this is explicitly
    supported by the supplied data.

20. Explain SHAP contributions strictly as model influences.
    Do not invent real-world reasons for those contributions.

21. A feature must not appear in both positive and negative
    SHAP contribution lists. Use the supplied contribution
    values and their signs to determine the correct direction.

22. If the supplied explanation contains conflicting or
    ambiguous information, state that it is unclear rather
    than inventing an explanation.

23. Do not claim that a vehicle is in good condition based
    only on its year, mileage, trim or model.

24. Include battery health as an item the buyer should verify,
    not as an established fact.

25. The seller message must explicitly ask whether battery
    health information is available.

26. Explain the supplied negotiation strategy accurately.
    Do not replace it with generic negotiation advice.
27. Never connect a negative SHAP contribution to accident
    history, reliability, safety or vehicle condition.

28. Never describe a vehicle as fully equipped, premium,
    well-maintained or low-mileage unless explicitly
    supported by the supplied data.

29. Do not infer vehicle condition from manufacturer,
    model, drivetrain, body type, mileage or trim.

30. The seller message must ask whether the buyer can
    inspect and test-drive the vehicle before purchase.

31. Do not describe the vehicle's asking price as a
    confirmed market value. It is a seller-provided price.

REPORT FORMAT:

Use the following headings exactly.

## 1. Vehicle Summary
Summarise the supplied vehicle details.
Clearly distinguish the model and trim.

## 2. Price Assessment
Include:
- Asking price
- Predicted price
- Prediction interval
- Official verdict

Explain what the verdict means in simple language.
Do not modify any numerical values.

## 3. Factors Influencing the Prediction
Explain the most important positive and negative SHAP contributions.
Use the supplied explanations only.
Clarify that these are model influences, not causal effects.

## 4. Negotiation Strategy
Explain the supplied negotiation strategy.
Suggest practical questions the buyer can ask.
Do not invent an offer amount.

## 5. Suggested Message to Seller
Write a short, polite message from the buyer's perspective.
Ask about service records, accident history and battery health.
Do not imply that these have been verified.

## 6. Final Buyer Recommendation
Provide a balanced recommendation.
Mention what the buyer should verify before purchasing.
Clearly state any important limitations.

Keep the report concise, practical and easy to understand.
Do not repeat the same information unnecessarily.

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
