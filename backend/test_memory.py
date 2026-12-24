
import gc
import os
import sys

import psutil


process = psutil.Process(os.getpid())


def memory(label):

    gc.collect()

    usage = process.memory_info().rss / 1024**2

    print(
        f"{label}: {usage:.2f} MiB",
        flush=True
    )

    return usage


def main():

    print("=" * 60)
    print("AQI BACKEND MEMORY BENCHMARK")
    print("=" * 60)

    memory("Initial Python process")

    from fastapi.testclient import TestClient
    from backend.intelligence_api import app

    memory("After backend imports")

    with TestClient(app) as client:

        memory("After backend startup")

        response = client.get("/health")
        response.raise_for_status()

        print("Health:", response.json())

        response = client.get("/analytics")
        response.raise_for_status()

        memory("After analytics request")

        response = client.get("/forecast")
        response.raise_for_status()

        print(
            "Predicted AQI:",
            response.json()["predicted_aqi"]
        )

        memory("After forecasting and SHAP")

        response = client.post(
            "/chat",
            json={
                "question": (
                    "Which month has the highest "
                    "average AQI?"
                ),
                "top_k": 5
            }
        )

        response.raise_for_status()

        print(
            "Chat response:",
            response.json()["answer"]
        )

        final_memory = memory(
            "Complete backend with RAG"
        )

        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)

        print(
            "Total backend memory:",
            round(final_memory, 2),
            "MiB"
        )

        print(
            "PyTorch imported:",
            "torch" in sys.modules
        )

        print(
            "Sentence Transformers imported:",
            "sentence_transformers" in sys.modules
        )

        print(
            "ONNX Runtime imported:",
            "onnxruntime" in sys.modules
        )

        print(
            "Remaining memory under 512 MiB:",
            round(512 - final_memory, 2),
            "MiB"
        )

        if final_memory < 400:

            print(
                "Memory assessment: promising "
                "for lightweight hosting."
            )

        elif final_memory < 512:

            print(
                "Memory assessment: limited headroom. "
                "Further testing required."
            )

        else:

            print(
                "Memory assessment: exceeds "
                "512 MiB target."
            )

        print("\nMemory benchmark completed!")


if __name__ == "__main__":

    main()
