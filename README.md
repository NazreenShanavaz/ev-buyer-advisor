# EV Buyer Advisor

### AI-Powered Used Electric Vehicle Valuation & Buyer Assistance

An end-to-end machine learning application that estimates fair prices for used electric vehicles, explains valuation results, and helps buyers make more informed purchasing decisions.

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/SHAP-Explainable%20AI-8A2BE2?style=flat-square" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=flat-square&logo=ollama&logoColor=white" />
  <img src="https://img.shields.io/badge/Qwen2.5-LLM-615CED?style=flat-square" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Pytest-Testing-0A9EDC?style=flat-square&logo=pytest&logoColor=white" />
  <img src="https://img.shields.io/badge/Domain-EV%20Analytics-2E8B57?style=flat-square" />
</p>

---

## Overview

Evaluating a used electric vehicle can be challenging. Vehicle age, mileage, manufacturer, model, drivetrain and trim all influence its asking price, while important factors such as battery health and vehicle condition may not be available in an online listing.

**EV Buyer Advisor** addresses this challenge through an integrated machine learning and AI-powered application.

Users can paste an unstructured used EV listing and receive an interactive valuation report containing a predicted fair price, an estimated prediction interval, model explanations, comparable historical listings and practical pre-purchase checks.

The project combines machine learning, conformal prediction, explainable AI and local LLM integration in a single application.

## Key Features

| Feature | Description |
|---|---|
| Price Prediction | Estimates used EV asking prices using a tuned Random Forest Regressor. |
| Prediction Intervals | Provides uncertainty estimates using group-based conformal prediction. |
| Explainable AI | Uses SHAP to explain global feature importance and individual predictions. |
| LLM-Based Extraction | Extracts structured vehicle details from unstructured listing descriptions using a local Qwen model. |
| Vehicle Validation | Validates manufacturer, model and trim against reference data. |
| Price Assessment | Compares the seller's asking price with the predicted price and estimated range. |
| Similar Vehicles | Retrieves comparable historical EV listings from the dataset. |
| What-If Analysis | Evaluates alternative mileage and model-year scenarios. |
| Buyer Checklist | Highlights important checks before purchasing a used EV. |

## Application Workflow

1. **Input:** User pastes a used EV listing.
2. **Information Extraction:** A locally hosted LLM extracts vehicle details.
3. **Validation:** Extracted manufacturer, model and trim are checked against reference data.
4. **Price Prediction:** The trained Random Forest model estimates the vehicle's asking price.
5. **Uncertainty Estimation:** Group-based conformal prediction generates a price interval.
6. **Explainability:** SHAP identifies the features influencing the prediction.
7. **Buyer Analysis:** The application retrieves similar historical listings and generates what-if scenarios.
8. **Output:** Streamlit displays an interactive buyer report.

## Machine Learning

### Dataset

The project uses the [USA Used Car Market Cars dataset](https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars), sourced from Hugging Face.

The original dataset contains approximately 1.61 million vehicle listings. A dedicated data-cleaning and filtering workflow was developed to identify battery electric vehicle (BEV) listings.

**Final dataset:**
- 31,292 unique vehicle records.
- Used battery electric vehicle listings.
- Asking prices in USD.
- Vehicle attributes including year, mileage, make, model, drivetrain, body type, CPO status and trim.

Detailed dataset exploration, filtering decisions, missing-value analysis and duplicate handling are documented in [`reports/data_cleaning_findings.md`](reports/data_cleaning_findings.md).

### Model Development

Multiple regression algorithms were evaluated:

- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- HistGradientBoosting Regressor

A tuned **Random Forest Regressor** was selected for the final valuation pipeline.

The preprocessing pipeline combines:
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- Hyperparameter tuning using cross-validation.

### Model Performance

The selected model was evaluated on a held-out test set.

| Evaluation Metric | Result |
|---|---:|
| MAE | $2,822.09 |
| RMSE | $5,242.70 |
| R² Score | 0.9443 |
| MAPE | 7.27% |
| Median Absolute Percentage Error | 5.16% |

The model achieved approximately **79.42% lower MAE** than a median-price baseline evaluated on the same test split.

These results reflect performance on the available historical dataset and do not guarantee the same accuracy for every vehicle or market segment.

## Prediction Uncertainty

To communicate uncertainty beyond a single point prediction, the project implements **group-based conformal prediction**.

The dataset is divided into:
- Training set: 64%
- Calibration set: 16%
- Test set: 20%

Calibration residuals are used to construct prediction intervals across five predicted-price groups:

- Under $20,000
- $20,000–$40,000
- $40,000–$60,000
- $60,000–$100,000
- Above $100,000

**Empirical test coverage: 89.82%**, against a target coverage level of 90%.

The intervals communicate uncertainty in the estimates. Coverage is empirical and is not guaranteed for every individual prediction or vehicle segment.

## Explainable AI — SHAP

The project integrates **SHAP (SHapley Additive exPlanations)** to interpret the Random Forest model.

SHAP is used to:

- Measure global feature importance.
- Explain individual vehicle price predictions.
- Identify positive and negative feature contributions relative to the model's baseline.
- Present model explanations in a buyer-friendly format.

This makes the valuation process more transparent than presenting a predicted price alone.

## Local LLM Integration

The application uses **Qwen 2.5 1.5B through Ollama** for local LLM-based information extraction.

The model processes unstructured vehicle listings and extracts:

- Model year
- Manufacturer
- Vehicle model
- Mileage
- Drivetrain
- Body type
- CPO status
- Trim
- Asking price

The extracted information is subsequently processed through deterministic validation and reference-data checks.

The LLM handles listing interpretation, while numerical valuation, prediction intervals and SHAP calculations are handled by the corresponding Python components.

The extraction workflow runs locally and does not require a paid LLM API.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| LLM | Ollama, Qwen 2.5 1.5B |
| Frontend | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Testing | Pytest |
| Development | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## Project Structure

```text
ev-buyer-advisor/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample_listings.txt
│
├── models/
│   ├── ev_price_random_forest.joblib
│   ├── group_conformal_calibration.joblib
│   └── vehicle_support_counts.joblib
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_uncertainty.ipynb
│   └── 04_explainability.ipynb
│
├── reports/
│   ├── figures/
│   ├── data_cleaning_findings.md
│   └── shap_global_importance.csv
│
├── src/
│   ├── data_cleaning.py
│   ├── explain.py
│   ├── llm_extract.py
│   ├── llm_report.py
│   ├── pipeline.py
│   └── vehicle_validator.py
│
├── tests/
│   ├── test_extraction.py
│   ├── test_llm_extraction.py
│   └── test_vehicle_validator.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Setup

### Prerequisites

- Python 3.10+
- Git
- Ollama
- Qwen 2.5 1.5B

### 1. Clone the Repository

```bash
git clone https://github.com/NazreenShanavaz/ev-buyer-advisor.git
cd ev-buyer-advisor
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up the Local LLM

Install [Ollama](https://ollama.com/) and download the model:

```bash
ollama pull qwen2.5:1.5b
```

Ensure the Ollama service is running locally.

### 5. Prepare Data and Model Artifacts

The raw and processed datasets and trained model artifacts are maintained locally and are not included in the Git repository.

Prepare the required files using the project notebooks and documented workflow before launching the application.

### 6. Run the Application

```bash
streamlit run app/app.py
```

The application will open in your default browser.

## Testing

Automated tests are implemented using Pytest.

Run the test suite:

```bash
python -m pytest -v
```

**Latest test result: 22 passed.**

The tests cover:
- LLM-based vehicle extraction.
- CPO detection and negative cases.
- Manufacturer, model and trim validation.
- Missing and invalid vehicle attributes.
- Vehicle year and mileage validation.

## Limitations

- The model is trained on historical US vehicle asking prices, not confirmed transaction prices.
- Battery health, accident history, vehicle condition and location are not included in the current prediction features.
- Some manufacturers, models and trims have limited training representation.
- Prediction intervals provide empirical coverage rather than guaranteed individual coverage.
- Random Forest predictions do not enforce strictly monotonic mileage-price relationships.
- Similar vehicle comparisons depend on the availability of sufficiently comparable historical records.
- LLM extraction may be affected by incomplete or ambiguous listing descriptions.

The application is intended as a decision-support tool and not as a substitute for professional vehicle inspection or valuation.

## Future Enhancements

- Incorporate battery health and battery degradation indicators.
- Include vehicle condition and accident history.
- Explore additional datasets and market sources.
- Improve valuation for underrepresented manufacturers and luxury EVs.
- Investigate monotonic regression approaches for mileage-related price behaviour.
- Expand automated testing and model monitoring.
- Deploy the application for public access.

---

## Author

**Nazreen Shanavaz**

B.Tech Computer Science & Engineering

[GitHub Profile](https://github.com/NazreenShanavaz)

---

*Built as a portfolio project exploring machine learning, explainable AI, uncertainty estimation and local LLM integration for used electric vehicle valuation.*