
import httpx
import json
import time


BASE_URL = "http://127.0.0.1:8000"


def test_health():

    print("\n" + "=" * 60)
    print("BACKEND HEALTH CHECK")
    print("=" * 60)

    response = httpx.get(
        f"{BASE_URL}/health",
        timeout=30
    )

    response.raise_for_status()

    print(json.dumps(response.json(), indent=2))


def test_chatbot():

    questions = [

        "Which month has the highest average AQI?",

        "Which month has the lowest average AQI?",

        "Compare the most polluted and least polluted months.",

        "What is the average AQI in our dataset?",

        "Why was Random Forest selected?",

        "Explain the forecast for January 1, 2025 using SHAP.",

        "What are the limitations of this project?",

        "What is today's AQI in Delhi?"

    ]

    passed = 0

    response_times = []

    for question in questions:

        print("\n" + "=" * 60)

        print("QUESTION:", question)

        print("=" * 60)

        try:

            start = time.perf_counter()

            response = httpx.post(

                f"{BASE_URL}/chat",

                json={
                    "question": question,
                    "top_k": 5
                },

                timeout=180

            )

            elapsed = time.perf_counter() - start

            print("STATUS CODE:", response.status_code)

            response.raise_for_status()

            data = response.json()

            print("\nROUTE:", data.get("route"))

            print(
                "ROUTING METHOD:",
                data.get("routing_method")
            )

            print(
                "RETRIEVAL METHOD:",
                data.get("retrieval_method")
            )

            print(
                "TOOLS USED:",
                data.get("tools_used")
            )

            print("\nAI ANSWER:\n")

            print(data["answer"])

            print("\nCITED SOURCES:")

            for source in data.get("sources", []):

                if source.get("cited"):

                    print(
                        f"[{source['citation_id']}] "
                        f"{source['source']}"
                    )

            print(
                "\nINVALID CITATIONS:",
                data.get("invalid_citations", [])
            )

            print("\nPERFORMANCE:")

            for key, value in data.get(
                "timing", {}
            ).items():

                print(f"{key}: {value}s")

            print(
                f"API response time: {elapsed:.4f}s"
            )

            if not data["answer"].strip():

                raise ValueError("Empty chatbot answer")

            if data.get("invalid_citations"):

                raise ValueError("Invalid citation IDs")

            response_times.append(elapsed)

            passed += 1

            print("\nAPI TEST PASSED")

        except Exception as exc:

            print("\nAPI TEST FAILED:", str(exc))

    print("\n" + "=" * 60)

    print("FINAL TEST SUMMARY")

    print("=" * 60)

    print(f"Total tests: {len(questions)}")

    print(f"Passed: {passed}")

    print(f"Failed: {len(questions) - passed}")

    if response_times:

        average = (
            sum(response_times)
            / len(response_times)
        )

        print(
            f"Average API response time: {average:.4f}s"
        )


def main():

    try:

        test_health()

        test_chatbot()

    except httpx.ConnectError:

        print(
            "Cannot connect to backend. "
            "Make sure Uvicorn is running on port 8000."
        )

    except Exception as exc:

        print("ERROR:", str(exc))


if __name__ == "__main__":

    main()
