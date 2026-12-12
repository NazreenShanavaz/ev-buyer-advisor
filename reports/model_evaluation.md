# Model Evaluation & Experimentation

## EV Buyer Advisor

This document presents the machine learning experimentation and evaluation process used to develop the EV Buyer Advisor valuation model. It covers baseline model comparison, model selection, final performance evaluation, prediction uncertainty and model explainability.

---

## 1. Evaluation Overview

The objective of this project is to develop a regression model capable of estimating the asking price of a used battery electric vehicle (BEV) based on its characteristics.

The evaluation process focuses on:

- Comparing multiple regression algorithms.
- Selecting a suitable model using cross-validation.
- Evaluating generalisation performance on held-out data.
- Quantifying prediction uncertainty using conformal prediction.
- Understanding model behaviour through SHAP explanations.
- Examining performance across different vehicle manufacturers and price segments.

The target variable is the vehicle's asking price in USD.

## 2. Dataset Preparation

The original dataset was filtered and cleaned to identify relevant used battery electric vehicle listings.

After data cleaning, filtering and VIN-based duplicate consolidation, the final dataset contained:

| Description | Records |
|---|---:|
| Original dataset | 1,614,161 |
| Final unique BEV records | 31,292 |

### Features

The final valuation pipeline uses eight input features:

| Feature | Type | Description |
|---|---|---|
| Year | Numerical | Vehicle model year |
| Mileage | Numerical | Recorded mileage in miles |
| Make | Categorical | Vehicle manufacturer |
| Model | Categorical | Vehicle model |
| Drivetrain | Categorical | Vehicle drivetrain configuration |
| Body Type | Categorical | Vehicle body classification |
| CPO | Categorical | Certified pre-owned status |
| Trim | Categorical | Vehicle trim or variant |

The target variable is `price`.

## 3. Baseline Model Comparison

Several regression algorithms were evaluated to identify a suitable approach for predicting used EV asking prices.

The initial baseline experiments used five-fold cross-validation on the training data.

### Models Evaluated

- Dummy Regressor
- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- HistGradientBoosting Regressor

### Cross-Validation Results

The following table presents the mean cross-validation MAE from the baseline model comparison.

| Model | Cross-Validation MAE |
|---|---:|
| Dummy Regressor (Median) | $13,926.72 |
| Linear Regression | $4,859.94 |
| Ridge Regression | $4,886.66 |
| Decision Tree (Default) | $4,216.80 |
| Decision Tree (Tuned) | $3,521.85 |
| Random Forest (Default) | $3,498.82 |
| Random Forest (Tuned) | $3,309.87 |
| HistGradientBoosting | $3,338.82 |

*Note: These results belong to the initial baseline experimentation. The HistGradientBoosting experiment used ordinal encoding, so its preprocessing setup differs from the one-hot encoded models.*

### Model Selection

The tuned Random Forest Regressor achieved the lowest cross-validation MAE among the evaluated models.

It was selected as the primary valuation model because of its performance on the baseline experiments and its ability to capture nonlinear relationships between vehicle characteristics and asking prices.

### Hyperparameter Tuning

The selected Random Forest model uses the following hyperparameters:

| Parameter | Selected Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 35 |
| `min_samples_split` | 10 |
| `min_samples_leaf` | 5 |
| `random_state` | 42 |

## 4. Final Model Evaluation

A separate evaluation workflow was developed to incorporate trim information and support prediction uncertainty estimation.

The dataset was divided into three subsets using a stratified split based on the eight most frequent manufacturers, with the remaining manufacturers grouped into an `Other` category.

### Data Split

| Dataset | Proportion | Records |
|---|---:|---:|
| Training | 64% | 20,026 |
| Calibration | 16% | 5,007 |
| Testing | 20% | 6,259 |
| **Total** | **100%** | **31,292** |

The training set was used to fit the Random Forest model, the calibration set was used to calculate conformal prediction thresholds, and the test set was used for evaluation.

### Preprocessing

The final pipeline applies:

**Numerical features**
- StandardScaler

**Categorical features**
- OneHotEncoder
- `handle_unknown="infrequent_if_exist"`
- `min_frequency=20`

The transformed feature matrix contains 261 features, including numerical and one-hot encoded categorical features.

### Final Test Results

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | $2,822.09 |
| Root Mean Squared Error (RMSE) | $5,242.70 |
| R² Score | 0.9443 |
| Mean Absolute Percentage Error (MAPE) | 7.27% |
| Median Absolute Percentage Error | 5.16% |

### Baseline Comparison

A median-price Dummy Regressor was evaluated on the same final test split.

| Model | Test MAE |
|---|---:|
| Dummy Regressor (Median) | $13,712.24 |
| Tuned Random Forest | $2,822.09 |

The Random Forest achieved approximately **79.42% lower MAE** than the median-price baseline.

This indicates that the model captures useful relationships between vehicle characteristics and historical asking prices.

The reported results describe performance on the available test data and should not be interpreted as guaranteed accuracy for individual vehicle valuations.

## 5. Performance Across Manufacturers

Model performance was also examined across individual manufacturers to identify differences in prediction accuracy.

### Lower MAE Groups

| Manufacturer | Test Records | MAE |
|---|---:|---:|
| Volkswagen | 288 | $1,509.09 |
| Nissan | 277 | $1,643.51 |
| Hyundai | 356 | $1,755.73 |
| Kia | 338 | $1,814.36 |
| Lexus | 59 | $1,900.41 |

### Higher MAE Groups

| Manufacturer | Test Records | MAE |
|---|---:|---:|
| Porsche | 190 | $7,409.32 |
| GMC | 122 | $6,388.97 |
| Lucid | 71 | $4,906.43 |
| Mercedes-Benz | 313 | $3,892.16 |
| Rivian | 197 | $3,615.27 |

The results show that prediction errors vary across manufacturers.

Higher errors for some manufacturers may reflect differences in price ranges, vehicle characteristics and training-data representation.

These results highlight the importance of examining model performance beyond overall evaluation metrics.

## 6. Prediction Uncertainty — Conformal Prediction

A point prediction alone does not communicate the uncertainty associated with an estimated vehicle price.

To address this, the project implements group-based conformal prediction using calibration residuals.

### Methods Explored

Three approaches were evaluated:

1. Global absolute-residual conformal prediction.
2. Normalized conformal prediction.
3. Group-based conformal prediction.

### Results

| Method | Test Coverage | Average Interval Width |
|---|---:|---:|
| Global Absolute Conformal | 90.35% | $11,881.24 |
| Normalized Conformal | 89.61% | $11,829.40 |
| Group-Based Conformal | 89.82% | $12,441.50 |

The group-based approach uses separate calibration quantiles for five predicted-price groups.

### Group-Based Calibration

| Predicted Price Group | Calibration Records | Quantile |
|---|---:|---:|
| Under $20,000 | 357 | $3,318.48 |
| $20,000–$40,000 | 3,026 | $4,176.26 |
| $40,000–$60,000 | 992 | $7,271.95 |
| $60,000–$100,000 | 538 | $13,689.30 |
| Above $100,000 | 94 | $34,336.35 |

### Test Coverage by Predicted Price Group

| Predicted Price Group | Test Records | Coverage |
|---|---:|---:|
| Under $20,000 | 456 | 91.23% |
| $20,000–$40,000 | 3,774 | 89.30% |
| $40,000–$60,000 | 1,252 | 90.42% |
| $60,000–$100,000 | 684 | 89.91% |
| Above $100,000 | 93 | 95.70% |

The overall empirical coverage of the group-based approach was approximately **89.82%**, close to the target coverage of 90%.

The interval width increases for higher predicted-price groups, reflecting greater uncertainty in the more expensive vehicle segments.

These coverage results are empirical. They do not establish guaranteed coverage for every manufacturer, price segment or individual vehicle.

## 7. Error Analysis Across Price Segments

The model was further evaluated across actual asking-price segments.

| Actual Price Segment | Test Records | MAE | MAPE |
|---|---:|---:|---:|
| Under $20,000 | 526 | $1,760.23 | 11.76% |
| $20,000–$40,000 | 3,706 | $1,948.57 | 6.65% |
| $40,000–$60,000 | 1,259 | $3,283.37 | 6.77% |
| $60,000–$100,000 | 657 | $5,674.77 | 7.52% |
| Above $100,000 | 111 | $14,902.02 | 11.00% |

The results show higher absolute errors among expensive EVs, while percentage errors are relatively higher at the lower and upper ends of the price distribution.

This suggests that the model's performance is not uniform across all price segments.

## 8. Model Explainability — SHAP

SHAP was integrated to interpret the trained Random Forest model.

The analysis was performed using TreeExplainer on a sample of 1,000 observations.

### Global Feature Importance

Mean absolute SHAP values were used to examine the relative influence of transformed model features.

| Feature | Mean Absolute SHAP Value |
|---|---:|
| Vehicle Year | 5,238.71 |
| AWD | 2,201.65 |
| Porsche | 2,195.00 |
| Mileage | 1,810.02 |
| BMW | 1,301.62 |
| FWD | 1,253.90 |
| Model X | 1,112.00 |
| Mercedes-Benz | 1,111.10 |
| Truck | 1,109.12 |
| Tesla | 838.20 |

The results indicate that vehicle year, drivetrain, manufacturer and mileage are among the influential features in the model.

### Individual Prediction Explanation

SHAP was also used to explain individual vehicle predictions.

For an example 2024 Audi Q8 e-tron Premium Plus listing:

| Attribute | Value |
|---|---:|
| Model Year | 2024 |
| Mileage | 14,334 miles |
| Drivetrain | AWD |
| Body Type | SUV |
| Trim | Premium Plus |
| Predicted Price | $38,297.63 |
| SHAP Baseline | Approximately $39,006 |

The sum of the individual SHAP contributions reconstructs the model prediction, subject to numerical precision.

The application groups transformed SHAP contributions into original vehicle attributes to make explanations easier to understand.

SHAP values describe model behaviour and feature contributions; they should not be interpreted as causal price adjustments.

## 9. Additional Model Behaviour Analysis

The project also examines how predicted prices change when individual vehicle characteristics are modified.

The what-if analysis changes one feature at a time while keeping the remaining vehicle details constant.

Experiments across BMW i4 eDrive35 and Tesla Model 3 Long Range listings generally showed decreasing predicted prices with increasing mileage.

However, small non-monotonic fluctuations were observed in some scenarios.

This is an expected limitation of unconstrained Random Forest regression, which does not enforce a strictly decreasing mileage-price relationship.

The application retains the model's original predictions and communicates this limitation rather than applying artificial price adjustments.

## 10. Evaluation Limitations

The evaluation results should be interpreted in the context of the dataset and experimental design.

Key limitations include:

- The target variable represents historical asking prices rather than confirmed transaction prices.
- Battery health, accident history, vehicle condition and geographic location are not included in the current model features.
- Some manufacturers and vehicle configurations have limited training representation.
- Expensive and luxury EVs exhibit higher absolute prediction errors.
- Conformal coverage is empirical and may vary across different vehicle groups.
- Random Forest predictions are not constrained to follow monotonic feature relationships.
- The held-out test set was used for additional subgroup analysis during experimentation; these analyses should be considered exploratory rather than independent confirmatory evaluations.

## 11. Conclusion

The final tuned Random Forest model achieved an MAE of $2,822.09 and an R² score of 0.9443 on the held-out test split.

The addition of group-based conformal prediction provides an estimated price interval, while SHAP improves the interpretability of individual valuations.

Combining these components with local LLM-based listing extraction and deterministic vehicle validation produces an end-to-end EV valuation application.

The project demonstrates how machine learning, uncertainty estimation, explainable AI and local language models can be integrated into a practical buyer decision-support tool.