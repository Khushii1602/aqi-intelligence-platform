
import json
import time

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

from backend.rag.embeddings import (
    EmbeddingEngine,
    MODEL_NAME,
    MODEL_REVISION,
    VECTOR_DIR
)


def main():

    queries = [
        "Which machine learning model was selected?",
        "What is the average AQI?",
        "Explain the Random Forest model.",
        "What are the MAE and RMSE values?",
        "Which pollutants influence AQI?",
        "Explain the January 1 2025 forecast.",
        "What are the limitations of the project?"
    ]

    with open(
        VECTOR_DIR / "chunks_metadata.json",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    texts = queries + [
        chunk["text"]
        for chunk in chunks
    ]

    print("Loading original PyTorch model...")

    original = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu"
    )

    print("Loading ONNX model...")

    optimized = EmbeddingEngine()

    # Warm up both inference runtimes

    original.encode(
        ["Warmup"],
        normalize_embeddings=True
    )

    optimized.encode(["Warmup"])

    start = time.perf_counter()

    old_vectors = original.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    old_time = time.perf_counter() - start

    start = time.perf_counter()

    new_vectors = optimized.encode(texts)

    new_time = time.perf_counter() - start

    similarities = np.sum(
        old_vectors * new_vectors,
        axis=1
    )

    print("\n" + "=" * 60)
    print("EMBEDDING COMPATIBILITY")
    print("=" * 60)

    for text, similarity in zip(
        texts,
        similarities
    ):

        print("\nTEXT:", text[:80])
        print(
            "Cosine similarity:",
            round(float(similarity), 8)
        )

    index = faiss.read_index(
        str(VECTOR_DIR / "aqi_index.faiss")
    )

    old_scores, old_ids = index.search(
        np.ascontiguousarray(
            old_vectors[:len(queries)],
            dtype=np.float32
        ),
        3
    )

    new_scores, new_ids = index.search(
        new_vectors[:len(queries)],
        3
    )

    matching = 0

    print("\nRETRIEVAL COMPATIBILITY")

    for i, question in enumerate(queries):

        same = np.array_equal(
            old_ids[i],
            new_ids[i]
        )

        matching += int(same)

        print("\nQUESTION:", question)
        print("Original ranking:", old_ids[i])
        print("ONNX ranking:", new_ids[i])
        print("Ranking matches:", same)

    print("\n" + "=" * 60)
    print("FINAL BENCHMARK")
    print("=" * 60)

    print("Original shape:", old_vectors.shape)
    print("ONNX shape:", new_vectors.shape)

    print(
        "Average cosine similarity:",
        float(similarities.mean())
    )

    print(
        "Minimum cosine similarity:",
        float(similarities.min())
    )

    print(
        "PyTorch inference seconds:",
        round(old_time, 6)
    )

    print(
        "ONNX inference seconds:",
        round(new_time, 6)
    )

    print(
        "Matching retrieval rankings:",
        f"{matching}/{len(queries)}"
    )

    assert old_vectors.shape == new_vectors.shape

    assert new_vectors.dtype == np.float32

    assert np.allclose(
        np.linalg.norm(new_vectors, axis=1),
        1.0,
        atol=1e-5
    )

    assert similarities.min() >= 0.999

    assert matching == len(queries)

    print("\nONNX COMPATIBILITY TEST PASSED!")


if __name__ == "__main__":

    main()
