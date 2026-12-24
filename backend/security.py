
import os
import time

from collections import deque
from threading import Lock, BoundedSemaphore
from fastapi import HTTPException


# CORS CONFIGURATION

def get_allowed_origins():

    local_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:3000"
    ]

    production_origins = os.getenv(
        "ALLOWED_ORIGINS", ""
    )

    origins = [
        origin.strip().rstrip("/")
        for origin in production_origins.split(",")
        if origin.strip()
    ]

    return list(
        dict.fromkeys(local_origins + origins)
    )


# GLOBAL RATE LIMITER

class RateLimiter:

    def __init__(self, max_requests, window_seconds):

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = deque()
        self.lock = Lock()

    def check(self):

        with self.lock:

            now = time.monotonic()

            while (
                self.requests
                and now - self.requests[0]
                >= self.window_seconds
            ):

                self.requests.popleft()

            if len(self.requests) >= self.max_requests:

                retry_after = max(
                    1,
                    int(
                        self.window_seconds
                        - (now - self.requests[0])
                    ) + 1
                )

                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Too many requests. "
                        "Please try again shortly."
                    ),
                    headers={
                        "Retry-After": str(retry_after)
                    }
                )

            self.requests.append(now)


# REQUEST LIMITS

chat_rate_limiter = RateLimiter(
    max_requests=15,
    window_seconds=60
)

forecast_rate_limiter = RateLimiter(
    max_requests=30,
    window_seconds=60
)


# CONCURRENT REQUEST PROTECTION

chat_semaphore = BoundedSemaphore(value=1)

forecast_semaphore = BoundedSemaphore(value=1)


def acquire_slot(semaphore):

    acquired = semaphore.acquire(
        blocking=False
    )

    if not acquired:

        raise HTTPException(
            status_code=503,
            detail=(
                "The server is processing another "
                "request. Please try again shortly."
            ),
            headers={"Retry-After": "5"}
        )
