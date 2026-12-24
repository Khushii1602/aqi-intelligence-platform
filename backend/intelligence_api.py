
import json
import logging

from pathlib import Path
from datetime import date
from threading import Lock
from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from ml.src.forecasting.forecast_engine import ForecastEngine
from backend.rag.rag_pipeline import RAGPipeline
from backend.rag.analytics_tools import AnalyticsTools


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "ml/data/processed/cleaned_aqi.csv"
)

METADATA_PATH = (
    ROOT / "ml/artifacts/model_metadata.json"
)

REPORTS = ROOT / "ml/reports"

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

resources = {}

rag_lock = Lock()


# =====================================================
# APPLICATION LIFESPAN
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting AQI Intelligence Platform")

    resources["engine"] = ForecastEngine()

    resources["analytics"] = AnalyticsTools()

    resources["data"] = pd.read_csv(
        DATA_PATH,
        parse_dates=["DATE"]
    ).sort_values("DATE")

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:

        resources["metadata"] = json.load(file)

    logger.info("Backend initialized successfully")

    yield

    resources.clear()

    logger.info("Backend stopped")


# =====================================================
# FASTAPI APPLICATION
# =====================================================

app = FastAPI(

    title="AQI Intelligence Platform",

    description=(
        "Explainable machine learning, historical "
        "air quality analytics, next-day forecasting "
        "and hybrid RAG-powered AI assistant."
    ),

    version="2.0.0",

    lifespan=lifespan

)


# =====================================================
# CORS CONFIGURATION
# =====================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000"
    ],

    allow_credentials=False,

    allow_methods=["GET", "POST"],

    allow_headers=["*"]

)


# =====================================================
# REQUEST SCHEMAS
# =====================================================

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )


class PollutionReading(BaseModel):

    date: date

    pm25: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    pm10: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    no2: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    so2: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    co: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    o3: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    aqi: float = Field(
        ge=0,
        le=500,
        allow_inf_nan=False
    )


class ForecastRequest(BaseModel):

    history: list[PollutionReading] = Field(
        min_length=14,
        max_length=366
    )

    explain: bool = True


# =====================================================
# ROOT ENDPOINT
# =====================================================

@app.get("/", tags=["System"])
def home():

    return {

        "application": "AQI Intelligence Platform",

        "version": "2.0.0",

        "status": "running",

        "documentation": "/docs",

        "model": resources["metadata"]["model_name"],

        "capabilities": [

            "Historical AQI analytics",

            "Next-day AQI forecasting",

            "SHAP explainability",

            "Hybrid RAG",

            "Intelligent tool calling",

            "Semantic and keyword retrieval"

        ]

    }


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/health", tags=["System"])
def health():

    return {

        "status": "healthy",

        "model_loaded": "engine" in resources,

        "dataset_loaded": "data" in resources,

        "analytics_loaded": "analytics" in resources,

        "rag_initialized": "rag" in resources

    }


# =====================================================
# MODEL INFORMATION
# =====================================================

@app.get("/model-info", tags=["Machine Learning"])
def model_info():

    return resources["metadata"]


@app.get("/model-comparison", tags=["Machine Learning"])
def model_comparison():

    path = REPORTS / "model_comparison.csv"

    if not path.exists():

        raise HTTPException(
            status_code=404,
            detail="Model comparison report unavailable"
        )

    data = pd.read_csv(path)

    return {

        "evaluation_split": "validation",

        "models": data.to_dict(
            orient="records"
        )

    }


# =====================================================
# HISTORICAL-DATA FORECAST
# =====================================================

@app.get("/forecast", tags=["Forecasting"])
def get_forecast(explain: bool = True):

    result = resources["engine"].predict(

        resources["data"],

        explain=explain

    )

    result["data_source"] = "Historical dataset"

    result["is_live"] = False

    result["notice"] = (
        "Forecast generated using the latest "
        "available historical observations. "
        "This is not a current live forecast."
    )

    return result


# =====================================================
# CUSTOM FORECAST
# =====================================================

@app.post("/forecast", tags=["Forecasting"])
def custom_forecast(request: ForecastRequest):

    try:

        rows = []

        for reading in request.history:

            rows.append({

                "DATE": reading.date.isoformat(),

                "PM2.5": reading.pm25,

                "PM10": reading.pm10,

                "NO2": reading.no2,

                "SO2": reading.so2,

                "CO": reading.co,

                "O3": reading.o3,

                "AQI": reading.aqi

            })

        history = pd.DataFrame(rows)

        result = resources["engine"].predict(

            history,

            explain=request.explain

        )

        result["data_source"] = "User supplied data"

        result["is_live"] = False

        return result

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )


# =====================================================
# HISTORICAL DATA
# =====================================================

@app.get("/historical", tags=["Historical Data"])
def historical_data(

    start_date: date | None = None,

    end_date: date | None = None,

    limit: int = Query(
        default=365,
        ge=1,
        le=2000
    )

):

    data = resources["data"].copy()

    if (
        start_date
        and end_date
        and start_date > end_date
    ):

        raise HTTPException(

            status_code=400,

            detail="Invalid date range"

        )

    if start_date:

        data = data[
            data["DATE"] >= pd.Timestamp(start_date)
        ]

    if end_date:

        data = data[
            data["DATE"] <= pd.Timestamp(end_date)
        ]

    total = len(data)

    data = data.tail(limit).copy()

    data["DATE"] = data["DATE"].dt.strftime(
        "%Y-%m-%d"
    )

    return {

        "total_matching_records": total,

        "returned_records": len(data),

        "data": data.to_dict(
            orient="records"
        )

    }


# =====================================================
# HISTORICAL AQI BY DATE
# =====================================================

@app.get(
    "/historical/{observation_date}",
    tags=["Historical Data"]
)
def historical_by_date(observation_date: date):

    return resources["analytics"].get_aqi_by_date(
        observation_date.isoformat()
    )


# =====================================================
# ANALYTICS DASHBOARD
# =====================================================

@app.get("/analytics", tags=["Analytics"])
def analytics():

    tools = resources["analytics"]

    data = resources["data"]

    monthly_trends = (

        data.set_index("DATE")["AQI"]

        .resample("MS")

        .mean()

        .dropna()

        .round(2)

    )

    trends = [

        {
            "month": index.strftime("%Y-%m"),
            "average_aqi": float(value)
        }

        for index, value in monthly_trends.items()

    ]

    return {

        **tools.dataset_summary(),

        "category_distribution":
            tools.category_distribution(),

        "yearly_statistics":
            tools.yearly_statistics(),

        "monthly_statistics":
            tools.monthly_statistics(),

        "monthly_trends": trends,

        "most_polluted_month":
            tools.most_polluted_month(),

        "least_polluted_month":
            tools.least_polluted_month(),

        "extreme_pollution_days":
            tools.extreme_pollution_days(),

        "pollutant_correlations":
            tools.pollutant_correlations()

    }


# =====================================================
# SHAP FEATURE IMPORTANCE
# =====================================================

@app.get("/feature-importance", tags=["Explainable AI"])
def feature_importance():

    path = REPORTS / "shap_feature_importance.csv"

    if not path.exists():

        raise HTTPException(

            status_code=404,

            detail="SHAP report unavailable"

        )

    data = pd.read_csv(path)

    return {

        "model": resources["metadata"]["model_name"],

        "method": "SHAP",

        "importance_type": "mean_absolute_shap",

        "features": data.head(15).to_dict(
            orient="records"
        )

    }


# =====================================================
# TEST PREDICTIONS
# =====================================================

@app.get("/test-predictions", tags=["Machine Learning"])
def test_predictions():

    path = REPORTS / "test_predictions.csv"

    if not path.exists():

        raise HTTPException(

            status_code=404,

            detail="Test predictions unavailable"

        )

    data = pd.read_csv(path)

    return {

        "evaluation_split": "test",

        "total_records": len(data),

        "predictions": data.to_dict(
            orient="records"
        )

    }


# =====================================================
# HYBRID RAG AI CHATBOT
# =====================================================

@app.post("/chat", tags=["AI Assistant"])
def chat(request: ChatRequest):

    try:

        # Lazy initialization avoids loading the
        # embedding model until the first chat request.

        with rag_lock:

            if "rag" not in resources:

                logger.info(
                    "Initializing hybrid RAG assistant"
                )

                resources["rag"] = RAGPipeline()

            pipeline = resources["rag"]

        result = pipeline.ask(

            question=request.question,

            top_k=request.top_k

        )

        return result

    except ValueError as exc:

        raise HTTPException(

            status_code=400,

            detail=str(exc)

        )

    except Exception:

        logger.exception("AI assistant request failed")

        raise HTTPException(

            status_code=503,

            detail=(
                "AI assistant temporarily unavailable. "
                "Check backend configuration."
            )

        )
