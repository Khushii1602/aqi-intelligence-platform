
import json

from backend.rag.query_router import QueryRouter


def main():

    router = QueryRouter()

    questions = [

        "What is the average AQI in our dataset?",

        "Which month has the highest average AQI?",

        "Which month has the lowest average AQI?",

        "What was the AQI on December 31, 2024?",

        "What are the model evaluation metrics?",

        "Which features are most important according to SHAP?",

        "What is the forecast for January 1, 2025?",

        "What is the difference between PM2.5 and PM10?",

        "What is today's AQI in Delhi?"

    ]

    for question in questions:

        print("\n" + "=" * 60)

        print("QUESTION:", question)

        try:

            result = router.route(question)

            print("ROUTE:", result["route"])

            output = json.dumps(
                result,
                indent=2,
                default=str
            )

            print(output[:2500])

        except Exception as exc:

            print("FAILED:", exc)


if __name__ == "__main__":

    main()
