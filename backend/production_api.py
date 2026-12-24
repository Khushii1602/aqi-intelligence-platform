
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.intelligence_api import app
from backend.security import (
    get_allowed_origins,
    chat_rate_limiter,
    forecast_rate_limiter,
    chat_semaphore,
    forecast_semaphore,
    acquire_slot
)


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env", override=False)


# =====================================================
# REMOVE OLD CORS CONFIGURATION
# =====================================================

app.user_middleware = [
    middleware
    for middleware in app.user_middleware
    if middleware.cls is not CORSMiddleware
]

app.middleware_stack = None


# =====================================================
# RATE LIMITING AND CONCURRENCY PROTECTION
# =====================================================

@app.middleware("http")
async def protect_expensive_endpoints(request, call_next):

    path = request.url.path.rstrip("/")
    method = request.method

    limiter = None
    semaphore = None

    if path == "/chat" and method == "POST":

        limiter = chat_rate_limiter
        semaphore = chat_semaphore

    elif path == "/forecast" and method in ("GET", "POST"):

        limiter = forecast_rate_limiter
        semaphore = forecast_semaphore

    acquired = False

    try:

        if limiter is not None:
            limiter.check()

        if semaphore is not None:

            acquire_slot(semaphore)
            acquired = True

        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"

        response.headers["X-Frame-Options"] = "DENY"

        response.headers["Referrer-Policy"] = "no-referrer"

        return response

    except HTTPException as exc:

        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers
        )

    finally:

        if acquired:
            semaphore.release()


# =====================================================
# PRODUCTION CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Accept"],
    expose_headers=["Retry-After"]
)


# =====================================================
# SECURITY STATUS ENDPOINT
# =====================================================

@app.get("/security-status", tags=["System"])
def security_status():

    return {
        "status": "enabled",
        "rate_limiting": {
            "enabled": True,
            "chat_requests_per_minute": 15,
            "forecast_requests_per_minute": 30,
            "scope": "global per worker"
        },
        "concurrency_protection": {
            "enabled": True,
            "maximum_concurrent_chat_requests": 1,
            "maximum_concurrent_forecast_requests": 1
        },
        "cors": {
            "enabled": True,
            "allowed_origins": get_allowed_origins()
        },
        "authentication_enabled": False
    }
