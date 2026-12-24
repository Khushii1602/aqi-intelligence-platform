
from fastapi import HTTPException
from fastapi.testclient import TestClient
from threading import BoundedSemaphore

from backend.production_api import app

from backend.security import (
    RateLimiter,
    acquire_slot,
    chat_rate_limiter,
    chat_semaphore
)


def test_rate_limiter():

    limiter = RateLimiter(
        max_requests=3,
        window_seconds=60
    )

    for _ in range(3):
        limiter.check()

    try:
        limiter.check()

    except HTTPException as exc:

        assert exc.status_code == 429
        assert "Retry-After" in exc.headers

        print("PASS: Rate limiter blocks excess requests")
        return

    raise AssertionError("Rate limiter failed")


def test_concurrency():

    semaphore = BoundedSemaphore(value=1)

    acquire_slot(semaphore)

    try:

        try:
            acquire_slot(semaphore)

        except HTTPException as exc:

            assert exc.status_code == 503

            print("PASS: Concurrent request blocked")
            return

        raise AssertionError("Concurrency protection failed")

    finally:
        semaphore.release()


def test_api():

    with TestClient(app) as client:

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

        print("PASS: Health endpoint")

        response = client.get("/security-status")

        assert response.status_code == 200
        assert response.json()["status"] == "enabled"

        print("PASS: Security status endpoint")

        response = client.get(
            "/health",
            headers={
                "Origin": "http://localhost:5173"
            }
        )

        assert response.headers.get(
            "access-control-allow-origin"
        ) == "http://localhost:5173"

        print("PASS: Allowed CORS origin")

        response = client.get(
            "/health",
            headers={
                "Origin": "https://untrusted.example"
            }
        )

        assert (
            "access-control-allow-origin"
            not in response.headers
        )

        print("PASS: Untrusted CORS origin not authorized")

        response = client.get("/health")

        assert response.headers.get(
            "x-content-type-options"
        ) == "nosniff"

        assert response.headers.get(
            "x-frame-options"
        ) == "DENY"

        assert response.headers.get(
            "referrer-policy"
        ) == "no-referrer"

        print("PASS: Security response headers")

        response = client.post(
            "/chat",
            json={
                "question": "A" * 2001,
                "top_k": 5
            }
        )

        assert response.status_code == 422

        print("PASS: Oversized question rejected")

        response = client.post(
            "/chat",
            json={
                "question": "What is AQI?",
                "top_k": 100
            }
        )

        assert response.status_code == 422

        print("PASS: Invalid retrieval limit rejected")

        # Test actual API concurrency protection
        # without making an external Groq request.

        acquire_slot(chat_semaphore)

        try:

            response = client.post(
                "/chat",
                json={
                    "question": "What is AQI?",
                    "top_k": 5
                }
            )

            assert response.status_code == 503

            print("PASS: API concurrency protection")

        finally:
            chat_semaphore.release()

        # Exhaust the local rate limiter without
        # consuming any Groq API quota.

        with chat_rate_limiter.lock:
            chat_rate_limiter.requests.clear()

        try:

            for _ in range(
                chat_rate_limiter.max_requests
            ):
                chat_rate_limiter.check()

            response = client.post(
                "/chat",
                json={
                    "question": "What is AQI?",
                    "top_k": 5
                }
            )

            assert response.status_code == 429

            assert "retry-after" in response.headers

            print("PASS: API rate limiting")

        finally:

            with chat_rate_limiter.lock:
                chat_rate_limiter.requests.clear()


def main():

    print("=" * 60)
    print("AQI PLATFORM - SECURITY TESTING")
    print("=" * 60)

    test_rate_limiter()

    test_concurrency()

    test_api()

    print("\n" + "=" * 60)
    print("ALL 11 SECURITY CHECKS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
