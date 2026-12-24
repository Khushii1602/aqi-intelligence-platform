
import json
from pathlib import Path

import numpy as np
import faiss
import onnxruntime as ort

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed"

VECTOR_DIR = BASE_DIR / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

EMBEDDING_DIMENSION = 384

MAX_LENGTH = 256


class EmbeddingEngine:

    def __init__(self):

        print("Loading lightweight ONNX embedding model...")

        model_path = hf_hub_download(
            repo_id=MODEL_NAME,
            filename="onnx/model.onnx",
            revision=MODEL_REVISION
        )

        tokenizer_path = hf_hub_download(
            repo_id=MODEL_NAME,
            filename="tokenizer.json",
            revision=MODEL_REVISION
        )

        self.tokenizer = Tokenizer.from_file(
            tokenizer_path
        )

        self.tokenizer.enable_truncation(
            max_length=MAX_LENGTH
        )

        self.tokenizer.enable_padding(
            pad_id=0,
            pad_token="[PAD]"
        )

        options = ort.SessionOptions()

        options.intra_op_num_threads = 2

        options.inter_op_num_threads = 1

        options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_names = {
            item.name
            for item in self.session.get_inputs()
        }

        self.output_names = [
            item.name
            for item in self.session.get_outputs()
        ]

        print("ONNX embedding model loaded!")
        print("Execution provider: CPU")
        print("Embedding dimension:", EMBEDDING_DIMENSION)

    @staticmethod
    def mean_pooling(token_embeddings, attention_mask):

        mask = attention_mask[:, :, None].astype(
            np.float32
        )

        summed_embeddings = np.sum(
            token_embeddings * mask,
            axis=1
        )

        summed_mask = np.clip(
            np.sum(mask, axis=1),
            a_min=1e-9,
            a_max=None
        )

        return summed_embeddings / summed_mask

    @staticmethod
    def normalize(embeddings):

        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        )

        return embeddings / np.maximum(
            norms,
            1e-12
        )

    def encode(self, texts):

        if isinstance(texts, str):
            texts = [texts]

        if not texts:

            return np.empty(
                (0, EMBEDDING_DIMENSION),
                dtype=np.float32
            )

        if not all(
            isinstance(text, str)
            for text in texts
        ):

            raise TypeError(
                "All inputs must be strings"
            )

        batches = []

        batch_size = 16

        for start in range(
            0,
            len(texts),
            batch_size
        ):

            batch = texts[
                start:start + batch_size
            ]

            encoded = self.tokenizer.encode_batch(
                batch
            )

            input_ids = np.asarray(
                [item.ids for item in encoded],
                dtype=np.int64
            )

            attention_mask = np.asarray(
                [
                    item.attention_mask
                    for item in encoded
                ],
                dtype=np.int64
            )

            token_type_ids = np.asarray(
                [
                    item.type_ids
                    for item in encoded
                ],
                dtype=np.int64
            )

            available_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids
            }

            model_inputs = {
                name: available_inputs[name]
                for name in self.input_names
            }

            output_name = (
                "last_hidden_state"
                if "last_hidden_state" in self.output_names
                else self.output_names[0]
            )

            token_embeddings = self.session.run(
                [output_name],
                model_inputs
            )[0]

            if token_embeddings.ndim != 3:

                raise RuntimeError(
                    "Unexpected ONNX output shape: "
                    f"{token_embeddings.shape}"
                )

            embeddings = self.mean_pooling(
                token_embeddings,
                attention_mask
            )

            embeddings = self.normalize(
                embeddings
            )

            batches.append(embeddings)

        result = np.concatenate(
            batches,
            axis=0
        )

        if result.shape[1] != EMBEDDING_DIMENSION:

            raise RuntimeError(
                "Unexpected embedding dimension"
            )

        if not np.isfinite(result).all():

            raise RuntimeError(
                "Non-finite embeddings detected"
            )

        return np.ascontiguousarray(
            result,
            dtype=np.float32
        )


def main():

    VECTOR_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        PROCESSED_DIR / "chunks.json",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:

        raise ValueError(
            "No document chunks available"
        )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    engine = EmbeddingEngine()

    embeddings = engine.encode(texts)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(
        index,
        str(VECTOR_DIR / "aqi_index.faiss")
    )

    with open(
        VECTOR_DIR / "chunks_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    config = {
        "embedding_model": MODEL_NAME,
        "embedding_runtime": "onnxruntime",
        "model_revision": MODEL_REVISION,
        "dimension": dimension,
        "total_vectors": int(index.ntotal),
        "similarity_metric": "cosine",
        "index_type": "IndexFlatIP"
    }

    with open(
        VECTOR_DIR / "index_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("\nVECTOR DATABASE SUMMARY")

    print("Total vectors:", index.ntotal)
    print("Dimensions:", dimension)
    print("Runtime: ONNX")
    print("Similarity: Cosine")
    print("Index type: IndexFlatIP")

    print("\nFAISS vector database created successfully!")


if __name__ == "__main__":

    main()
