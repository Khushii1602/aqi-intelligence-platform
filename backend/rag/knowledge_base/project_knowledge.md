# AQI Intelligence Platform — Project Knowledge Base

## Project Overview

The AQI Intelligence Platform combines machine learning, historical pollution analytics, explainable AI, hybrid retrieval-augmented generation, and an interactive React dashboard.

## Dataset

- Original records: 1,461 daily observations.
- Historical period: January 1, 2021 to December 31, 2024.
- Feature-engineered records: 1,447.
- Model input features: 70.
- Pollutants: PM2.5, PM10, NO2, SO2, CO and O3.
- Historical average AQI: 222.06.

## Feature Engineering

The model uses historical pollutant observations, lag features, rolling averages, rolling standard deviations and calendar features.

Lag periods include 1, 2, 3, 7 and 14 days. Rolling features use previous observations to prevent target leakage.

## Machine Learning Models

The evaluated models include Linear Regression, Ridge Regression, Random Forest, XGBoost and a persistence baseline.

Random Forest was selected because it achieved the lowest validation MAE of approximately 36.68.

The selected Random Forest contains 200 decision trees with a maximum depth of 8.

## Model Performance

Final held-out test results:

- MAE: 29.26
- RMSE: 38.83
- R-squared: 0.8820
- Persistence baseline MAE: 32.97
- Test MAE improvement over persistence: approximately 11.25%.

R-squared measures explained variance and must not be described as classification accuracy.

Model selection was based on validation performance. The selected model and persistence baseline were evaluated on the final test set.

## Explainable AI

SHAP explains how individual features contribute to model predictions.

The three most important global features are:

- PM2.5_LAG_1: 37.36
- AQI_LAG_1: 35.91
- PM10_LAG_1: 22.37

These values represent mean absolute SHAP contributions, not percentages.

SHAP explanations describe model behavior and do not establish causal relationships.

## Forecasting

The model generates one-day-ahead point predictions.

For December 31, 2024, the actual AQI was 136 and the predicted AQI was approximately 144.66.

Using historical observations through December 31, 2024, the model predicted an AQI of 179.13 for January 1, 2025, classified as Moderate.

This is a historical-data forecast, not a current live AQI reading.

The forecasting API supports newer user-supplied observations when at least 14 consecutive days of compatible pollution measurements are provided.

## Indian AQI Categories

- Good: 0–50
- Satisfactory: 51–100
- Moderate: 101–200
- Poor: 201–300
- Very Poor: 301–400
- Severe: 401–500

## RAG Architecture

The AI assistant uses FAISS semantic retrieval, BM25 keyword retrieval and Reciprocal Rank Fusion.

The embedding model is all-MiniLM-L6-v2 running through ONNX Runtime.

Groq provides language model inference using openai/gpt-oss-20b.

An intelligent query router selects analytical tools or knowledge retrieval according to the question.

The assistant provides source citations when supported by retrieved evidence.

## Limitations

The bundled dataset ends on December 31, 2024.

The application does not have an integrated live AQI data feed.

Newer compatible observations can be submitted through the forecasting API.

Predictions are estimates and are not guaranteed to match actual future pollution levels.

The model produces point estimates rather than calibrated prediction intervals.

The assistant must not invent current AQI measurements, unsupported statistics or causal explanations.