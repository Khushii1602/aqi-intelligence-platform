# AQI Intelligence Platform

A modular machine-learning project for preparing environmental data and developing AQI prediction models.

**Status:** In development — data preprocessing and model components are implemented; the integrated training workflow, API and dashboard are not yet complete.

## Implemented components

- CSV and Excel data loading, input validation and data cleaning.
- Air-quality feature engineering and processed dataset generation.
- Model classes for linear regression, random forest and XGBoost.
- Configuration files and reusable dataset, evaluation and model-persistence utilities.

## Architecture

```text
Raw environmental data
    ↓
Validation and preprocessing
    ↓
Feature engineering
    ↓
Processed data → ML model components
    ↓
Planned: integrated training, API and dashboard
```

## Project structure

| Folder | Purpose |
| --- | --- |
| `ml/data/` | Raw data and generated datasets |
| `ml/src/preprocessing/` | Loading, validation and cleaning |
| `ml/src/feature_engineering/` | Feature engineering |
| `ml/src/models/` | Model classes and training scaffold |
| `ml/src/evaluation/` | Evaluation and reporting utilities |
| `ml/configs/` | Model and training settings |
| `backend/` | API scaffold and dependency definitions |
| `frontend/` | React/Vite starter |
| `docs/` | Architecture documentation |

## Run the data pipeline

From the repository root, use a Python environment with pandas, NumPy and openpyxl installed.

```bash
cd ml
mkdir -p data/processed
python test_pipeline.py
```

The script loads the included Excel dataset, validates it, engineers features and writes `data/processed/processed_data.csv`. Review the source data and requirements before running it.

## Roadmap

- Complete the model training and evaluation workflow.
- Add time-series and deep-learning models.
- Integrate explainability, FastAPI endpoints and a React analytics dashboard.
- Validate local deployment, tests and production-readiness.

## License

[MIT License](LICENSE)
