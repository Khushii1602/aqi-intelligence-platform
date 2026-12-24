
import time

from backend.rag.rag_pipeline import RAGPipeline

def main():

    pipeline = RAGPipeline()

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

    first_times = []
    repeated_times = []

    for round_number in range(2):

        print("\n" + "=" * 65)

        print(
            "FIRST REQUESTS"
            if round_number == 0
            else "REPEATED REQUESTS"
        )

        print("=" * 65)

        for question in questions:

            start = time.perf_counter()

            try:

                result = pipeline.ask(question)

                elapsed = time.perf_counter() - start

                print("\nQUESTION:", question)
                print("ROUTE:", result["route"])
                print("METHOD:", result["routing_method"])
                print("TOOLS:", result["tools_used"])
                print("CACHE HIT:", result["cache_hit"])

                print(
                    "INVALID CITATIONS:",
                    result["invalid_citations"]
                )

                print(
                    "TIMING:",
                    result["timing"]
                )

                print(
                    "RESPONSE TIME:",
                    round(elapsed, 6),
                    "seconds"
                )

                print("ANSWER:", result["answer"])

                if round_number == 0:

                    first_times.append(elapsed)

                else:

                    repeated_times.append(elapsed)

            except Exception as error:

                print("FAILED:", str(error))

    print("\n" + "=" * 65)
    print("OPTIMIZATION BENCHMARK")
    print("=" * 65)

    print("First requests completed:", len(first_times))
    print("Repeated requests completed:", len(repeated_times))

    if first_times:

        first_average = (
            sum(first_times) / len(first_times)
        )

        print(
            "First request average:",
            round(first_average, 6),
            "seconds"
        )

    if repeated_times:

        repeated_average = (
            sum(repeated_times) / len(repeated_times)
        )

        print(
            "Repeated request average:",
            round(repeated_average, 6),
            "seconds"
        )

    if (
        len(first_times) == len(questions)
        and len(repeated_times) == len(questions)
    ):

        improvement = (
            (first_average - repeated_average)
            / first_average
        ) * 100

        print(
            "Repeated-request latency reduction:",
            round(improvement, 2),
            "%"
        )

    print("Benchmark completed!")

if __name__ == "__main__":
    main()