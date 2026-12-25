# AQI Intelligence Platform

### Explainable Machine Learning | Hybrid RAG | Environmental Intelligence

An end-to-end environmental intelligence platform combining time-series forecasting, explainable machine learning, historical pollution analytics, retrieval-augmented generation, and an interactive web dashboard.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![React](https://img.shields.io/badge/React-19-61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-orange)
![RAG](https://img.shields.io/badge/RAG-Hybrid-purple)
![ONNX](https://img.shields.io/badge/ONNX-Optimized-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Live Demo

| Resource | Link |
|---|---|
| Live Application | [Launch Dashboard](https://aqi-intelligence-platform.vercel.app) |
| Backend API | [Render API](https://aqi-intelligence-backend.onrender.com) |
| API Documentation | [Swagger UI](https://aqi-intelligence-backend.onrender.com/docs) |
| Health Check | [API Health](https://aqi-intelligence-backend.onrender.com/health) |

> The backend is hosted on Render's free tier. Initial requests may experience cold-start delays.

---

## Project Overview

Air pollution analysis requires more than predicting a numerical AQI value. Understanding historical trends, identifying influential pollutants, explaining predictions, and making analytical insights accessible are equally important.

The AQI Intelligence Platform addresses these requirements through an integrated system that combines:

- Time-series machine learning
- Historical pollution analytics
- Explainable AI using SHAP
- Hybrid retrieval-augmented generation
- Intelligent query routing and analytical tool calling
- Lightweight ONNX inference
- RESTful API services
- Interactive React dashboards

The platform transforms historical environmental observations into interpretable forecasts and conversational analytical insights.

---

## Key Results

| Metric | Result |
|---|---:|
| Historical observations | 1,461 |
| Dataset coverage | 2021–2024 |
| Feature-engineered observations | 1,447 |
| Model input features | 70 |
| Selected model | Random Forest |
| Test MAE | 29.26 |
| Test RMSE | 38.83 |
| Test R² | 0.8820 |
| MAE improvement over persistence baseline | 11.25% |
| RAG memory reduction | 58.19% |
| Embedding dimensions | 384 |
| Analytical tools | 12 |
| Knowledge base chunks | 11 |

---

## System Architecture

```mermaid
flowchart TD
    A[Historical Pollution Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Chronological Data Split]
    D --> E[Model Training and Evaluation]
    E --> F[Random Forest Model]
    F --> G[Forecast Engine]
    F --> H[SHAP Explainability]

    B --> I[Analytics Engine]

    J[Project Knowledge Base] --> K[Document Ingestion]
    K --> L[Text Chunking]
    L --> M[ONNX Embeddings]
    M --> N[FAISS Vector Index]
    L --> O[BM25 Keyword Index]

    P[User Question] --> Q[Intelligent Query Router]
    Q --> I
    Q --> R[Hybrid Retriever]
    N --> R
    O --> R
    R --> S[Reciprocal Rank Fusion]
    S --> T[Context Construction]
    I --> T
    T --> U[Groq LLM]
    U --> V[Citation Validation]
    V --> W[AI Response]

    G --> X[FastAPI Backend]
    H --> X
    I --> X
    W --> X

    X --> Y[React Dashboard]
```

---

## Core Features

### 1. AQI Forecasting

- One-day-ahead AQI prediction.
- Historical pollutant lag features.
- Rolling statistical features.
- Calendar-based seasonal patterns.
- Automated model selection using validation MAE.
- Forecasting with user-supplied pollution observations through the API.
- AQI category classification.

### 2. Historical Pollution Analytics

- Monthly and yearly AQI trends.
- AQI category distribution.
- Pollutant correlation analysis.
- Most and least polluted months.
- Extreme pollution observations.
- Date-specific historical AQI lookup.

### 3. Explainable AI

- Global SHAP feature importance.
- Local prediction explanations.
- Positive and negative feature contributions.
- Model prediction transparency.
- SHAP summary and waterfall visualizations.

### 4. AI-Powered Conversational Assistant

- Natural-language questions about the project and dataset.
- Semantic retrieval using FAISS.
- Keyword retrieval using BM25.
- Reciprocal Rank Fusion.
- Intelligent query routing.
- Structured analytical tool calling.
- Evidence-grounded responses.
- Source citations and citation validation.
- Explicit handling of unavailable live data.

### 5. Interactive Dashboard

The React frontend provides six integrated modules:

| Module | Functionality |
|---|---|
| Overview | Key metrics and historical trends |
| Analytics | Pollution statistics and visualizations |
| Forecast | Historical-data AQI prediction |
| Explainability | SHAP feature contributions |
| AI Assistant | Conversational analytics and RAG |
| System Status | API health and model information |

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Frontend | React, Vite, CSS |
| Visualization | Recharts, Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn, Pydantic |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Explainability | SHAP |
| Semantic Retrieval | FAISS |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Embedding Model | all-MiniLM-L6-v2 |
| Inference Runtime | ONNX Runtime |
| LLM Provider | Groq |
| Language Model | openai/gpt-oss-20b |
| Document Processing | LangChain text splitters, PyPDF |
| Frontend Deployment | Vercel |
| Backend Deployment | Render |
| Version Control | Git, GitHub |

---

## Dataset

The platform uses 1,461 daily historical pollution observations covering January 2021 through December 2024.

### Input Variables

| Variable | Description |
|---|---|
| PM2.5 | Fine particulate matter |
| PM10 | Particulate matter |
| NO2 | Nitrogen dioxide |
| SO2 | Sulfur dioxide |
| CO | Carbon monoxide |
| O3 | Ground-level ozone |
| AQI | Air Quality Index |
| Date | Observation date |

### Preprocessing

The preprocessing pipeline performs:

- Column standardization.
- Date construction and validation.
- Duplicate removal.
- Missing-value handling.
- Invalid pollutant-value filtering.
- Chronological sorting.
- Daily observation continuity checks.

The cleaned dataset contains 1,461 observations, while feature engineering produces 1,447 usable observations.

---

## Feature Engineering

The forecasting model uses 70 input features.

### Calendar Features

- Month
- Day
- Day of week
- Day of year
- Weekend indicator
- Cyclical month encoding

### Lag Features

Historical pollutant and AQI observations are incorporated using:

- 1-day lag
- 2-day lag
- 3-day lag
- 7-day lag
- 14-day lag

### Rolling Features

- 3-day rolling mean
- 7-day rolling mean
- 14-day rolling mean
- 7-day rolling standard deviation

Rolling statistics are shifted to use historical observations rather than current-day target information.

This helps prevent target leakage during forecasting.

---

## Machine Learning Methodology

A chronological train-validation-test split is used to preserve the temporal structure of the dataset.

| Split | Percentage | Records |
|---|---:|---:|
| Training | 70% | 1,012 |
| Validation | 15% | 217 |
| Testing | 15% | 218 |

The evaluated models include:

- Persistence baseline
- Linear Regression
- Ridge Regression
- Random Forest
- XGBoost

The best model is selected using validation MAE and retrained on the combined training and validation data before final test evaluation.

### Validation Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | **36.68** | **47.89** | **0.6597** |
| Ridge Regression | 38.15 | 49.55 | 0.6357 |
| Linear Regression | 38.98 | 50.52 | 0.6213 |
| XGBoost | 40.03 | 50.65 | 0.6194 |
| Persistence | 41.09 | 56.48 | 0.5267 |

Random Forest was selected because it achieved the lowest validation MAE.

### Selected Model Configuration

```python
RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)
```

### Final Held-Out Test Performance

| Metric | Random Forest | Persistence |
|---|---:|---:|
| MAE | **29.26** | 32.97 |
| RMSE | **38.83** | 43.44 |
| R² | **0.8820** | 0.8524 |

The selected model achieves approximately 11.25% lower test MAE than the persistence baseline.

R² represents explained variance and should not be interpreted as classification accuracy.

The test evaluation is a one-step-ahead backtest using observed historical inputs.

---

## Explainable AI with SHAP

SHAP TreeExplainer is used to understand how individual features contribute to Random Forest predictions.

### Global Feature Importance

| Feature | Mean Absolute SHAP Value |
|---|---:|
| PM2.5_LAG_1 | 37.36 |
| AQI_LAG_1 | 35.91 |
| PM10_LAG_1 | 22.37 |
| DAY_OF_YEAR | 2.67 |
| PM2.5_ROLLING_3 | 2.44 |

The results indicate that recent particulate matter concentrations and previous-day AQI are influential inputs to the forecasting model.

SHAP values describe model behavior rather than causal relationships.

### Historical Prediction Example

| Parameter | Value |
|---|---|
| Date | December 31, 2024 |
| Actual AQI | 136.00 |
| Predicted AQI | 144.66 |
| Absolute error | 8.66 |
| AQI category | Moderate |

---

## Forecasting Engine

The forecasting engine accepts at least 14 consecutive days of compatible historical pollution observations.

It performs:

1. Input validation.
2. Chronological sorting.
3. Lag feature generation.
4. Rolling feature generation.
5. Calendar feature generation.
6. Model inference.
7. AQI category classification.
8. Optional SHAP explanation.

### Example Forecast

| Parameter | Value |
|---|---|
| Historical observations through | December 31, 2024 |
| Forecast date | January 1, 2025 |
| Predicted AQI | 179.13 |
| Category | Moderate |
| Forecast horizon | 1 day |

This is a historical-data forecast, not a current live AQI measurement.

Newer compatible observations can be submitted through the forecasting API.

---

## Hybrid RAG Architecture

The AI assistant combines retrieval-augmented generation with structured analytical tools.

```mermaid
flowchart TD
    A[User Question] --> B[Query Router]
    B --> C{Query Type}
    C -->|Analytical| D[Analytics Tools]
    C -->|Knowledge| E[Hybrid Retrieval]
    C -->|Unavailable Live Data| F[Direct Response]

    E --> G[FAISS Semantic Search]
    E --> H[BM25 Keyword Search]
    G --> I[Reciprocal Rank Fusion]
    H --> I

    D --> J[Context Builder]
    I --> J
    J --> K[Groq LLM]
    K --> L[Citation Validation]
    L --> M[Final Answer]
    F --> M
```

### Document Ingestion

The ingestion pipeline supports Markdown, text, and PDF documents.

Documents are processed into structured sections with source metadata.

### Text Chunking

Recursive character-based splitting is used with:

- Chunk size: 500 characters.
- Chunk overlap: 100 characters.

### Semantic Retrieval

The all-MiniLM-L6-v2 embedding model converts text into normalized 384-dimensional vectors.

FAISS IndexFlatIP performs inner-product similarity search over normalized embeddings, equivalent to cosine similarity ranking.

### Keyword Retrieval

BM25 provides lexical matching for technical terms, pollutant names, model names, and numerical concepts.

### Reciprocal Rank Fusion

Semantic and keyword rankings are combined using:

$$
RRF(d)=\sum_{r}\frac{1}{k+rank_r(d)}
$$

The implementation uses a rank constant of 60.

### Query Routing

The query router combines deterministic rules and LLM-assisted routing to select relevant analytical tools or knowledge retrieval.

### Grounded Generation

The language model receives retrieved documents and structured analytical results.

Responses are designed to include source citations and avoid unsupported claims.

Citation identifiers are validated against available sources. Citation validation does not independently guarantee factual correctness.

---

## Analytical Tool Calling

The assistant supports 12 analytical tools.

| Tool | Function |
|---|---|
| dataset_summary | Dataset statistics |
| yearly_statistics | Annual AQI trends |
| monthly_statistics | Monthly AQI trends |
| most_polluted_month | Highest average monthly AQI |
| least_polluted_month | Lowest average monthly AQI |
| extreme_pollution_days | Extreme historical observations |
| category_distribution | AQI category statistics |
| pollutant_correlations | Pollutant correlations |
| get_model_performance | ML evaluation metrics |
| get_feature_importance | SHAP feature importance |
| get_latest_forecast | Saved historical-data forecast |
| get_aqi_by_date | Date-specific historical AQI |

Structured tool execution allows numerical answers to be calculated from project data rather than relying exclusively on language model generation.

### Example Questions

- Which month has the highest average AQI?
- Why was Random Forest selected?
- What are the model's MAE and RMSE?
- Which features contribute most to predictions?
- What was the AQI on December 31, 2024?
- Can the model forecast using newer observations?
- What are the limitations of the platform?

---

## Performance Optimization

### Lightweight ONNX Embeddings

The embedding pipeline uses ONNX Runtime instead of loading the full PyTorch-based sentence-transformer runtime in production.

| Local RAG Memory Measurement | RSS |
|---|---:|
| Original implementation | 551.66 MiB |
| ONNX implementation | 230.64 MiB |
| Memory reduction | **58.19%** |

The complete backend, including initialized forecasting and RAG components, measured approximately 367.92 MiB RSS during local testing.

### Embedding Parity

The ONNX implementation was compared with the original embedding implementation.

- Embedding dimensions: 384.
- Tested embeddings: 14.
- Average cosine similarity: approximately 1.0.
- Matching retrieval rankings: 7/7 tested queries.

### Response Caching

An in-memory LRU cache reduces repeated language model requests.

- Maximum entries: 128.
- Cache TTL: 600 seconds.
- Thread-safe cache access.
- Cache keys include the question, retrieval configuration and model.

### Local Cache Benchmark

| Request Type | Average Pipeline Time |
|---|---:|
| Initial requests | 0.599179 seconds |
| Repeated requests | 0.000180 seconds |

Seven of eight repeated benchmark queries were cache hits. The remaining query used a direct-response route.

These measurements are local benchmark results, not guaranteed production latency or memory limits.

---

## API Reference

### System Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application information |
| GET | /health | Service health |
| GET | /security-status | Security configuration |
| GET | /docs | Interactive API documentation |

### Machine Learning Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /model-info | Model metadata |
| GET | /model-comparison | Validation results |
| GET | /test-predictions | Held-out test predictions |
| GET | /feature-importance | SHAP feature importance |
| GET | /forecast | Forecast using bundled data |
| POST | /forecast | Forecast using supplied observations |

### Analytics Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /analytics | Historical pollution analytics |
| GET | /historical | Historical observations |
| GET | /historical/{observation_date} | Date-specific AQI |

### AI Assistant Endpoint

| Method | Endpoint | Description |
|---|---|---|
| POST | /chat | Hybrid RAG and analytical tool execution |

Example request:

```json
{
  "question": "Which machine learning model was selected and why?",
  "top_k": 5
}
```

The response includes the generated answer, routing information, executed tools, retrieved sources, citation validation results, caching status, and performance measurements.

---

## Production Security

The backend includes:

- Environment-based secret management.
- Configurable CORS allowlist.
- Request validation using Pydantic.
- Chat rate limiting.
- Forecast rate limiting.
- Concurrency controls.
- Security response headers.
- Generic internal error responses.

| Security Control | Configuration |
|---|---|
| Chat requests | 15 per minute |
| Forecast requests | 30 per minute |
| Concurrent chat operations | 1 |
| Concurrent forecast operations | 1 |
| Maximum question length | 2,000 characters |
| Retrieval top_k | 1–10 |

Rate limits are global per worker rather than authenticated per-user quotas.

Authentication is not currently implemented.

---

## Repository Structure

```text
aqi-intelligence-platform/
│
├── backend/
│   ├── intelligence_api.py
│   ├── production_api.py
│   ├── security.py
│   ├── requirements.txt
│   ├── test_api.py
│   ├── test_memory.py
│   ├── test_security.py
│   │
│   └── rag/
│       ├── knowledge_base/
│       ├── processed/
│       ├── vector_store/
│       ├── document_loader.py
│       ├── chunker.py
│       ├── embeddings.py
│       ├── retriever.py
│       ├── hybrid_retriever.py
│       ├── analytics_tools.py
│       ├── tool_registry.py
│       ├── query_router.py
│       ├── llm_service.py
│       ├── rag_pipeline.py
│       └── chat_cli.py
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── api.js
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── ml/
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   ├── artifacts/
│   ├── reports/
│   ├── scripts/
│   └── src/
│       ├── preprocessing/
│       ├── feature_engineering/
│       └── forecasting/
│
├── docs/
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## Local Installation

### Prerequisites

- Python 3.12
- Node.js and npm
- Git
- Groq API key for AI assistant functionality

### 1. Clone the Repository

```bash
git clone https://github.com/Khushii1602/aqi-intelligence-platform.git
cd aqi-intelligence-platform
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Backend Dependencies

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

Never commit API keys or private environment files.

### 5. Start the Backend

```bash
python -m uvicorn backend.production_api:app --host 127.0.0.1 --port 8000 --workers 1
```

Backend:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

### 6. Start the Frontend

Open another terminal:

```bash
cd frontend
npm install
```

Create a `.env` file inside the frontend directory:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Start the development server:

```bash
npm run dev
```

Open:

http://127.0.0.1:5173

---

## Rebuilding the ML Pipeline

The repository includes trained model artifacts and processed data for application inference.

To reproduce the training pipeline, install the additional development dependencies:

```bash
pip install openpyxl xgboost matplotlib seaborn
```

Run:

```bash
python -m ml.scripts.prepare_data
python -m ml.scripts.train_models
python -m ml.scripts.visualize_results
python -m ml.scripts.explain_model
python -m ml.scripts.test_forecast
```

---

## Rebuilding the RAG Knowledge Base

Install the additional document-processing dependencies:

```bash
pip install pypdf langchain-text-splitters
```

Add or update documents inside:

```text
backend/rag/knowledge_base/
```

Rebuild the retrieval index:

```bash
python -m backend.rag.document_loader
python -m backend.rag.chunker
python -m backend.rag.embeddings
```

Launch the command-line assistant:

```bash
python -m backend.rag.chat_cli
```

---

## Testing

The project includes API, security, forecasting, retrieval, optimization, and memory testing scripts.

```bash
python -m backend.test_security
python -m backend.test_memory
```

With the local backend running on port 8000:

```bash
python -m backend.test_api
```

Validation performed during development includes:

- Historical forecast consistency checks.
- Analytical tool execution.
- Query routing tests.
- Hybrid retrieval smoke tests.
- ONNX embedding parity tests.
- Citation identifier validation.
- API response checks.
- CORS validation.
- Rate-limit enforcement.
- Concurrency-limit enforcement.

The security test suite passed 11 checks during local development.

---

## Deployment

### Backend — Render

- Python runtime.
- FastAPI production application.
- Single Uvicorn worker.
- Environment-based configuration.
- Lazy RAG initialization.
- Health-check endpoint.
- Lightweight ONNX embedding runtime.

### Frontend — Vercel

- React and Vite production build.
- Environment-configured backend URL.
- Responsive dashboard.
- REST API integration.

```mermaid
flowchart LR
    A[User Browser] --> B[Vercel Frontend]
    B -->|HTTPS REST API| C[Render FastAPI Backend]
    C --> D[Random Forest and SHAP]
    C --> E[Historical Analytics]
    C --> F[Hybrid RAG]
    F --> G[Groq LLM API]
```

---

## Limitations

- The bundled historical dataset ends on December 31, 2024.
- The platform does not currently integrate a live AQI data feed.
- Forecasts are one-day-ahead point estimates.
- Calibrated prediction intervals are not implemented.
- Forecast reliability depends on input quality and distribution stability.
- SHAP explanations do not establish causality.
- RAG responses may still contain factual errors.
- Free-tier hosting may introduce cold-start delays.
- In-memory caches and rate limits reset when the backend restarts.
- Authentication and persistent per-user quotas are not implemented.

---

## Future Enhancements

- Real-time environmental data integration.
- Multi-city pollution forecasting.
- Weather and meteorological feature integration.
- Probabilistic forecasting and uncertainty estimation.
- Automated model drift detection.
- Scheduled model retraining.
- Expanded authoritative environmental knowledge base.
- Persistent distributed caching.
- User authentication and personalized analytics.
- Containerized production infrastructure.
- Continuous integration and deployment workflows.

---

## Author

**Satakshi Wadhwa**

B.Tech — Mechanical and Automation Engineering  
Indira Gandhi Delhi Technical University for Women

Interests: Artificial Intelligence, Machine Learning, Software Engineering, Data Analytics, and Applied Research.

[GitHub Profile](https://github.com/Khushii1602)

---

## License

This project's source code is distributed under the MIT License. See the LICENSE file for details.

Third-party datasets, models, and dependencies remain subject to their respective licenses and usage conditions.

---

Built with Python, Machine Learning, Explainable AI, Hybrid RAG, FastAPI and React.
