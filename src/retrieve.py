"""Retrieve relevant manual sections from the local ChromaDB vector store."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "maintenance_manual_sections"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
ERROR_CODE_RE = re.compile(r"\bE-\d{3}\b")


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved manual chunk plus source metadata and exact-match status."""

    requested_error_code: str
    text: str
    metadata: dict[str, Any]
    distance: float | None
    exact_match: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_error_code": self.requested_error_code,
            "exact_match": self.exact_match,
            "distance": self.distance,
            "metadata": self.metadata,
            "text": self.text,
        }


def extract_error_code(error_code_field: str) -> str:
    """Extract the canonical E-### identifier from a sensor-log error field."""
    match = ERROR_CODE_RE.search(error_code_field)
    if not match:
        raise ValueError(f"Could not extract an E-### error code from: {error_code_field!r}")
    return match.group(0)


def get_embedding_model() -> SentenceTransformer:
    """Load the cached local embedding model without network access."""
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


def retrieve_manual_chunks(error_code_field: str, top_k: int = 2) -> list[RetrievalResult]:
    """Retrieve top manual chunks and flag whether each is an exact code match."""
    requested_error_code = extract_error_code(error_code_field)
    model = get_embedding_model()
    collection = get_collection()

    query_text = f"{requested_error_code} {error_code_field}"
    query_embedding = model.encode(
        [query_text],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].tolist()

    raw_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = raw_results.get("documents", [[]])[0]
    metadatas = raw_results.get("metadatas", [[]])[0]
    distances = raw_results.get("distances", [[]])[0]

    results: list[RetrievalResult] = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        metadata = metadata or {}
        exact_match = metadata.get("error_code") == requested_error_code
        results.append(
            RetrievalResult(
                requested_error_code=requested_error_code,
                text=document,
                metadata=metadata,
                distance=distance,
                exact_match=exact_match,
            )
        )

    return results


def print_results(error_code_field: str) -> None:
    """Print retrieval results for CLI verification."""
    print(f"\nQuery: {error_code_field}")
    results = retrieve_manual_chunks(error_code_field)
    for index, result in enumerate(results, start=1):
        metadata = result.metadata
        print(f"Result {index}:")
        print(f"  requested_error_code: {result.requested_error_code}")
        print(f"  exact_match: {result.exact_match}")
        print(f"  distance: {result.distance}")
        print(f"  section_reference: {metadata.get('section_reference')}")
        print(f"  metadata_error_code: {metadata.get('error_code')}")
        print(f"  section_heading: {metadata.get('section_heading')}")
        print(f"  text_preview: {result.text[:220].replace(chr(10), ' ')}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve local manual chunks by sensor error code.")
    parser.add_argument("error_code", help='Sensor-log error field, e.g. "E-204: Bearing Overheat"')
    args = parser.parse_args()
    print_results(args.error_code)


if __name__ == "__main__":
    main()
