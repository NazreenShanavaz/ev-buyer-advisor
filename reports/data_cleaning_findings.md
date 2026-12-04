# EV Buyer Advisor — Data Collection & Cleaning Findings

## 1. Project Overview

The EV Buyer Advisor is designed to estimate a fair asking price for a used electric vehicle using its specifications and condition.

The initial data preparation stage focuses on collecting used EV listings, identifying data-quality issues, removing unsuitable records, and preparing a vehicle-level dataset for exploratory data analysis and machine learning.

## 2. Dataset Selection

**Dataset:** USA Used Car Market — Cars.com  
**Source:** [Hugging Face — KTHESAT/usa-used-car-market-cars-com](https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com)

The original dataset contains:

- **1,614,161 records**
- **30 columns**

Relevant attributes include make, model, year, trim, price, mileage, fuel type, drivetrain, engine, VIN, and stock type.

## 3. Initial EV Filtering

A preliminary filter was applied using the following fuel labels:

- Electric
- Battery Electric
- All-Electric

This produced **53,177 potential electric vehicle listings**.

The selected records were not assumed to be perfectly classified as battery-electric vehicles. The source's fuel labels were inconsistent, so additional model-level checks were necessary.

## 4. Data Quality Findings

### Missing values

The following important columns had no missing values in the preliminary EV dataset:

- Make
- Model
- Year
- Price
- Mileage
- Drivetrain
- VIN

### Price investigation

Initial price checks identified:

- 747 listings with a price of $0.
- 748 listings with a price below $1,000.
- 143 listings with a price above $200,000.

Several low-price records appeared to contain placeholder or missing prices. High-priced listings included luxury EVs such as Rolls-Royce Spectre and Porsche Taycan models, so they were not automatically treated as invalid.

### Mileage investigation

Some listings had unusually high mileage. Records above 200,000 miles were inspected and retained because there was not enough evidence to classify them as invalid.

## 5. Used EV Selection

The dataset contained both new and used vehicles.

| Stock type | Listings |
|---|---:|
| Used | 32,704 |
| New | 20,473 |
| Total | 53,177 |

Since the project focuses on used EV price estimation, new vehicle listings were excluded.

## 6. Price Cleaning

Listings with prices below $1,000 were removed.

| Metric | Result |
|---|---:|
| Used EV listings before cleaning | 32,704 |
| Listings removed | 520 |
| Listings after price cleaning | 32,184 |

Legitimate high-value listings were retained rather than applying an arbitrary upper price limit.

## 7. Preliminary BEV Model Filtering

The dataset contained some vehicles that could be hybrids, plug-in hybrids, hydrogen fuel-cell vehicles, or otherwise ambiguous models despite being labelled as electric.

A first-pass model-level exclusion list was applied to remove clearly unsuitable vehicles. Ambiguous model and trim combinations were also reviewed.

After this filtering:

| Metric | Result |
|---|---:|
| Records before model filtering | 32,184 |
| Records after model filtering | 31,579 |
| Records removed | 605 |

**Important limitation:** This is a preliminary BEV filtering process, not a complete VIN-level powertrain verification. Some ambiguous classifications may remain and should be considered when interpreting model results.

## 8. Duplicate VIN Investigation

A VIN (Vehicle Identification Number) identifies an individual vehicle.

The dataset contained multiple advertisements for some vehicles, sometimes from different dealerships.

Duplicate VIN investigation found:

- 31,579 listings before deduplication.
- 560 listings belonged to duplicate-VIN groups.
- 274 unique VINs appeared more than once.
- No conflicting makes, models, or model years were found among duplicate VIN records.
- 23 VINs had different mileage readings.
- 36 VINs had different trim descriptions.

The mileage differences were generally small, suggesting duplicate advertisements or slightly different listing updates.

## 9. Deduplication Strategy

To prevent the same physical vehicle from being counted multiple times, duplicate listings were consolidated into one record per VIN.

The following aggregation strategy was used:

| Attribute | Aggregation method |
|---|---|
| Make | First value |
| Model | First value |
| Year | First value |
| Trim | Most frequent value (mode) |
| Asking price | Median |
| Mileage | Median |
| Listing count | Number of original listings |

The median was selected for price and mileage because it is less sensitive to unusually high or low values than the mean.

## 10. Final Dataset After Deduplication

| Metric | Result |
|---|---:|
| Records before deduplication | 31,579 |
| Unique vehicles after deduplication | 31,293 |
| Duplicate VIN groups consolidated | 274 |
| Duplicate VINs remaining | 0 |
| Missing values in selected columns | 0 |

The resulting dataset contains **31,293 unique vehicle records**.

## 11. Current Dataset Columns

The current vehicle-level dataset contains:

- `vin`
- `make`
- `model`
- `year`
- `trim`
- `price_usd`
- `mileage_miles`
- `listing_count`

## 12. Current Status

The initial data collection, price cleaning, preliminary model filtering, and VIN deduplication stages are complete.

The dataset is ready for the next stage: Exploratory Data Analysis (EDA).

### Upcoming tasks

1. Analyse price, year, and mileage distributions.
2. Identify the most frequently represented manufacturers and models.
3. Investigate outliers and unusual values.
4. Examine relationships between vehicle attributes and asking prices.
5. Decide which features should be used for modelling.

**Note:** The current dataset is a prepared working dataset. Its BEV classification is still preliminary, and further validation may be required before treating every record as a confirmed battery-electric vehicle.

## 13. Initial Numerical and Categorical Analysis

The deduplicated dataset contains 31,293 unique vehicle records.

### Numerical summary

| Feature | Mean | Median | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Year | 2023.12 | 2023 | 2008 | 2027 |
| Price (USD) | 38,960.07 | 33,076 | 2,500 | 597,800 |
| Mileage (miles) | 33,775.83 | 25,389 | 0 | 300,017 |
| Listing count | 1.01 | 1 | 1 | 5 |

### Initial observations

1. The mean asking price is higher than the median, suggesting a right-skewed price distribution.
2. Mileage also has a higher mean than median, suggesting that high-mileage records influence the average.
3. Most vehicles are from model years 2023 and 2024.
4. Most VINs originally appeared in only one listing.

### Manufacturer distribution

- Unique manufacturers: 36
- Unique models: 141
- Most represented manufacturer: Tesla (9,556 vehicles).
- Tesla represents approximately 30.5% of the dataset.

The manufacturer distribution is imbalanced, which may affect model performance across different brands.

Further distribution analysis and outlier investigation are required.

## 14. Distribution Analysis

Histograms were created to examine the distributions of vehicle prices, mileage, and model years.

### Price distribution

- The asking price distribution is positively skewed (right-skewed).
- Most vehicles are concentrated in the lower-to-middle price ranges.
- A small number of luxury EVs have substantially higher asking prices.
- The mean price ($38,960.07) is higher than the median ($33,076).

**Finding:** The price distribution is not normally distributed and contains a long upper tail. Extreme values require further investigation before any removal decisions.

### Mileage distribution

- Mileage is positively skewed.
- Most vehicles have relatively low mileage.
- A smaller number of vehicles have considerably higher mileage.
- The distribution extends to approximately 300,000 miles.

**Finding:** Mileage has a long upper tail. High-mileage records should be investigated rather than automatically removed.

### Model year distribution

- Most vehicles are from model years 2023–2025.
- Older EVs are less represented.
- The dataset includes model years from 2008 to 2027.

**Finding:** The dataset is concentrated around recent EV models. The representation of older and future model years should be examined during further validation.

### Overall observations

1. Price and mileage are positively skewed.
2. Extreme values may influence statistical summaries and model performance.
3. The dataset contains more recent EVs than older models.
4. Further outlier investigation is required before deciding whether transformations or filtering are appropriate.

## 15. Outlier Detection Using the IQR Method

The Interquartile Range (IQR) method was applied to identify potential outliers in vehicle prices and mileage.

The bounds were calculated using:

- IQR = Q3 − Q1
- Lower bound = Q1 − 1.5 × IQR
- Upper bound = Q3 + 1.5 × IQR

### Results

| Metric | Price (USD) | Mileage (Miles) |
|---|---:|---:|
| Q1 | 25,720 | 14,483 |
| Q3 | 44,957 | 43,250 |
| IQR | 19,237 | 28,767 |
| Lower bound | -3,135.50 | -28,667.50 |
| Upper bound | 73,812.50 | 86,400.50 |
| Potential outliers | 1,808 | 2,171 |
| Percentage | 5.78% | 6.94% |

### Observations

1. Approximately 5.78% of vehicles have prices above the calculated upper IQR bound.
2. Approximately 6.94% of vehicles have mileage above the calculated upper IQR bound.
3. Both lower bounds are negative, so no observations are flagged as lower-side outliers.
4. Some high-priced vehicles may represent legitimate luxury EVs.
5. Some high-mileage vehicles may represent legitimate used vehicles.

### Decision

Potential outliers were retained at this stage.

The IQR method identifies statistical outliers, not necessarily incorrect records. Further investigation is required before removing any observations.

### Deduplication Verification

A final validation was performed after consolidating duplicate VIN records.

- VINs with multiple original listings: 274
- Unique vehicle records: 31,293
- Duplicate VINs remaining after consolidation: 0

The validation confirms that each vehicle in the prepared dataset is represented by a single VIN record.

Median aggregation was used for asking price and mileage when multiple advertisements existed for the same VIN.

### Suspicious Price Record Exclusion

One listing was excluded from the modelling dataset after manual investigation.

- **Vehicle:** 2024 Tesla Model Y
- **VIN:** 7SAYGDED4RF053836
- **Listed price:** $3,300
- **MSRP:** $50,630
- **Mileage:** 34,861 miles
- **Seller:** IMS Demo Account

**Reason for exclusion:** The listed price was considered unreliable and potentially not representative of the vehicle's actual asking price. The seller was identified as an IMS Demo Account, and the price was unusually low relative to the vehicle's MSRP and age.

The record was preserved separately for audit purposes and excluded from model training.