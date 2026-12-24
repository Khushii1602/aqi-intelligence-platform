
# AQI Intelligence Platform

## Project Overview

The AQI Intelligence Platform is an explainable
machine learning system for one-day-ahead air
quality forecasting and historical pollution analysis.

## Dataset

The historical dataset contains 1,461 daily
observations from January 1, 2021 to December 31, 2024.

The measured variables include:

- PM2.5
- PM10
- NO2
- SO2
- CO
- Ozone
- AQI

After feature engineering, 1,447 observations
are available for model development.

## Feature Engineering

The forecasting model uses 70 input features.

These include:

- Calendar features
- Day of week
- Day of year
- Weekend indicators
- Cyclical month encoding
- Lag features of 1, 2, 3, 7 and 14 days
- Rolling averages of 3, 7 and 14 days
- Seven-day rolling standard deviation

Only historical pollutant observations are used
to forecast the following day's AQI.

## Machine Learning Models

The following models were evaluated:

- Persistence Baseline
- Linear Regression
- Ridge Regression
- Random Forest
- XGBoost

Random Forest was selected based on the lowest
validation mean absolute error.

## Model Performance

Selected model: Random Forest

Number of decision trees: 200

Test MAE: 29.26 AQI points

Test RMSE: 38.83 AQI points

Test R-squared: 0.8820

Persistence baseline test MAE: 32.97

Test MAE improvement over baseline: approximately 11.25%.

R-squared represents explained variance.
It must not be interpreted as classification accuracy.

## Explainable Artificial Intelligence

SHAP is used to explain the Random Forest predictions.

The most influential features on the test dataset are:

1. Previous-day PM2.5: 37.36 mean absolute SHAP value
2. Previous-day AQI: 35.91 mean absolute SHAP value
3. Previous-day PM10: 22.37 mean absolute SHAP value

SHAP contributions explain model behavior.
They do not establish causal relationships.

## Historical Prediction Example

Date: December 31, 2024

Actual AQI: 136

Predicted AQI: 144.66

Absolute prediction error: 8.66

Both values belong to the Moderate category.

## Forecast Example

Forecast date: January 1, 2025

Predicted AQI: 179.13

Category: Moderate

The forecast uses historical observations ending
December 31, 2024.

This is not a live AQI forecast.

## Indian AQI Categories

Good: 0 to 50

Satisfactory: 51 to 100

Moderate: 101 to 200

Poor: 201 to 300

Very Poor: 301 to 400

Severe: 401 to 500

## System Limitations

The historical dataset ends in December 2024.

Current forecasts require recent compatible
pollution observations.

The model requires at least 14 consecutive days
of historical pollution readings.

The model does not independently establish the
causes of air pollution.

Forecasts are estimates, not guaranteed outcomes.
