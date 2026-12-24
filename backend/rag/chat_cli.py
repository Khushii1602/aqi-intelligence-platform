
from backend.rag.rag_pipeline import RAGPipeline


def main():

    print("=" * 60)

    print("AQI INTELLIGENCE - ADVANCED AI ASSISTANT")

    print("=" * 60)

    pipeline = RAGPipeline()

    print("\nAsk anything about the AQI project.")

    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Goodbye!")

            break

        if not question:
            continue

        try:

            result = pipeline.ask(question)

            print("\n" + "=" * 60)

            print("ROUTE:", result["route"])

            if result["tools_used"]:

                print("\nTOOLS EXECUTED:")

                for tool in result["tools_used"]:

                    print("-", tool)

            print("\nAI ASSISTANT:\n")

            print(result["answer"])

            print("\nSOURCES:")

            cited_sources = [
                source
                for source in result["sources"]
                if source["cited"]
            ]

            if not cited_sources:
                print("No explicit citations.")

            for source in cited_sources:

                print(
                    f"[{source['citation_id']}] "
                    f"{source['source']}"
                )

                if source["similarity_score"] is not None:

                    print(
                        "    Similarity:",
                        source["similarity_score"]
                    )

            if result["invalid_citations"]:

                print(
                    "\nInvalid citations:",
                    result["invalid_citations"]
                )

            print("\nPERFORMANCE:")

            for name, value in result["timing"].items():

                print(f"{name}: {value}s")

            print("=" * 60 + "\n")

        except Exception as exc:

            print("\nError:", exc)


if __name__ == "__main__":

    main()
