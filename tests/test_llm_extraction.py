
from src.llm_extract import extract_vehicle_details


listing = """
2023 Hyundai Kona Electric SEL.
Certified Pre-Owned vehicle.
Only 18,500 miles.
Front-wheel drive, electric SUV.
"""

result = extract_vehicle_details(listing)

print("Extracted Vehicle Details:")
print(result)
