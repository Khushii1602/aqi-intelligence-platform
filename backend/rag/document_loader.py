
from pathlib import Path
import json

from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

PROCESSED_DIR = BASE_DIR / "processed"


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".txt",
        ".md"
    }

    @staticmethod
    def load_pdf(path):

        reader = PdfReader(str(path))

        documents = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            text = text.strip()

            if text:

                documents.append({

                    "text": text,

                    "metadata": {

                        "source": path.name,

                        "page": page_number,

                        "file_type": "pdf"

                    }

                })

        return documents

    @staticmethod
    def load_text(path):

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            return []

        return [

            {

                "text": text,

                "metadata": {

                    "source": path.name,

                    "page": None,

                    "file_type": path.suffix[1:]

                }

            }

        ]

    @classmethod
    def load_documents(cls):

        documents = []

        if not KNOWLEDGE_DIR.exists():

            raise FileNotFoundError(
                "Knowledge base folder not found"
            )

        files = sorted(

            path for path in KNOWLEDGE_DIR.rglob("*")

            if path.is_file()

            and path.suffix.lower()
            in cls.SUPPORTED_EXTENSIONS

        )

        if not files:

            raise ValueError(
                "No supported knowledge documents found"
            )

        for path in files:

            print(f"Loading: {path.name}")

            try:

                if path.suffix.lower() == ".pdf":

                    loaded = cls.load_pdf(path)

                else:

                    loaded = cls.load_text(path)

                documents.extend(loaded)

                print(
                    f"Extracted {len(loaded)} text sections"
                )

                if not loaded:

                    print(
                        "WARNING: No extractable text found"
                    )

            except Exception as exc:

                print(
                    f"ERROR loading {path.name}: {exc}"
                )

        if not documents:

            raise ValueError(
                "No readable document content extracted"
            )

        return documents

    @classmethod
    def save_documents(cls, documents):

        PROCESSED_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            PROCESSED_DIR / "documents.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                documents,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"\nDocuments saved to: {output_path}"
        )


def main():

    print("=" * 60)

    print("AQI RAG - DOCUMENT INGESTION")

    print("=" * 60)

    documents = DocumentLoader.load_documents()

    DocumentLoader.save_documents(documents)

    total_characters = sum(

        len(document["text"])

        for document in documents

    )

    print("\nINGESTION SUMMARY")

    print("Text sections:", len(documents))

    print("Total characters:", total_characters)

    print("\nDocument ingestion successful!")


if __name__ == "__main__":

    main()
