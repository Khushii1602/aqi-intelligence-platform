
from pathlib import Path
import json

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed"


class DocumentChunker:

    def __init__(
        self,
        chunk_size=500,
        chunk_overlap=100
    ):

        self.splitter = RecursiveCharacterTextSplitter(

            chunk_size=chunk_size,

            chunk_overlap=chunk_overlap,

            separators=[
                "\n## ",
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ],

            length_function=len

        )

    def create_chunks(self, documents):

        chunks = []

        for document in documents:

            text = document["text"]

            metadata = document["metadata"]

            sections = self.splitter.split_text(
                text
            )

            for section in sections:

                chunk_id = (
                    f"chunk_{len(chunks):05d}"
                )

                chunks.append({

                    "chunk_id": chunk_id,

                    "text": section,

                    "metadata": metadata.copy(),

                    "character_count": len(section)

                })

        return chunks


def main():

    print("=" * 60)
    print("AQI RAG - DOCUMENT CHUNKING")
    print("=" * 60)

    input_path = (
        PROCESSED_DIR / "documents.json"
    )

    with open(
        input_path,
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    chunker = DocumentChunker()

    chunks = chunker.create_chunks(
        documents
    )

    if not chunks:

        raise ValueError(
            "No chunks generated"
        )

    output_path = (
        PROCESSED_DIR / "chunks.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Original sections:", len(documents))

    print("Generated chunks:", len(chunks))

    print(
        "Average chunk length:",
        round(
            sum(
                len(c["text"])
                for c in chunks
            ) / len(chunks),
            2
        )
    )

    print("\nSAMPLE CHUNK")

    print(chunks[0]["text"])

    print("\nMetadata:")

    print(chunks[0]["metadata"])

    print("\nChunking completed successfully!")


if __name__ == "__main__":

    main()
