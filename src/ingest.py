"""Load maintenance manual PDF sections into the local ChromaDB vector store."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "maintenance_manual.pdf"
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "maintenance_manual_sections"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

SECTION_HEADING_RE = re.compile(
    r"^(Section\s+\d+\.\d+:\s+(E-\d{3})[^\n]*)",
    re.MULTILINE,
)
SECTION_REFERENCE_RE = re.compile(r"(Section\s+\d+\.\d+)")


@dataclass(frozen=True)
class ManualChunk:
    """One section-level manual chunk ready for vector storage."""

    chunk_id: str
    text: str
    metadata: dict[str, str]


def load_pdf_text(pdf_path: Path = PDF_PATH) -> str:
    """Extract plain text from every page of the maintenance manual."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Maintenance manual not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    page_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(page_text)


def chunk_manual_by_section(text: str) -> list[ManualChunk]:
    """Split manual text into chunks using section headings as boundaries."""
    matches = list(SECTION_HEADING_RE.finditer(text))
    if not matches:
        raise ValueError("No manual sections found. Expected headings like 'Section 4.2: E-204 ...'.")

    chunks: list[ManualChunk] = []
    for index, match in enumerate(matches):
        heading = " ".join(match.group(1).split())
        error_code = match.group(2)
        section_match = SECTION_REFERENCE_RE.search(heading)
        if not section_match:
            raise ValueError(f"Could not extract section reference from heading: {heading}")

        section_reference = section_match.group(1)
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunk_text = "\n".join(line.strip() for line in text[start:end].splitlines() if line.strip())

        section_id = section_reference.lower().replace(" ", "-").replace(".", "-")
        chunk_id = f"manual:{section_id}:{error_code.lower()}"
        chunks.append(
            ManualChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                metadata={
                    "section_reference": section_reference,
                    "section_heading": heading,
                    "error_code": error_code,
                    "source_file": "maintenance_manual.pdf",
                },
            )
        )

    return chunks


def get_embedding_model() -> SentenceTransformer:
    """Load the local cached sentence-transformers model without network access."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)


def get_collection() -> chromadb.Collection:
    """Open the persistent local Chroma collection."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_manual() -> tuple[int, int]:
    """Embed section chunks and upsert them into the persistent vector store."""
    text = load_pdf_text()
    chunks = chunk_manual_by_section(text)
    model = get_embedding_model()
    collection = get_collection()

    embeddings = model.encode(
        [chunk.text for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[chunk.metadata for chunk in chunks],
        embeddings=embeddings,
    )

    return len(chunks), collection.count()


def print_ingestion_summary(sample_size: int = 3) -> None:
    """Run ingestion and print a compact verification summary."""
    chunks_created, collection_count = ingest_manual()
    collection = get_collection()
    sample = collection.get(limit=sample_size, include=["metadatas", "documents"])

    print(f"Chunks parsed from PDF: {chunks_created}")
    print(f"Total chunks in Chroma collection: {collection_count}")
    print("Sample metadata:")
    for chunk_id, metadata in zip(sample["ids"], sample["metadatas"]):
        print(f"- {chunk_id}: {metadata}")


if __name__ == "__main__":
    print_ingestion_summary()
