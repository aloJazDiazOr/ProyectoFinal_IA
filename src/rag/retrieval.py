"""PDF chunking, Ollama embeddings, and persistent ChromaDB retrieval."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chromadb
import ollama
import pymupdf
from dotenv import load_dotenv
from sqlalchemy import select

from src.database.db import get_session, init_db
from src.database.models import Document
from .demo_docs import ensure_demo_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "edugestion_documents_v1"
load_dotenv(PROJECT_ROOT / ".env")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


@dataclass
class Chunk:
    text: str
    page: int
    section: str
    number: int


def _client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_HOST, timeout=180)


def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _split_long(text: str, max_chars: int = 1000) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


def extract_chunks(pdf_path: Path) -> tuple[int, list[Chunk]]:
    result: list[Chunk] = []
    number = 0
    with pymupdf.open(pdf_path) as pdf:
        page_count = pdf.page_count
        for page_index, page in enumerate(pdf, start=1):
            lines = page.get_text("text", sort=True).splitlines()
            section = "Texto general"
            body: list[str] = []

            def flush() -> None:
                nonlocal number, body
                for part in _split_long(" ".join(body)):
                    number += 1
                    result.append(Chunk(part, page_index, section, number))
                body = []

            for line in lines:
                clean = line.strip()
                if not clean or clean.startswith("DOCUMENTO FICTICIO") or clean.startswith("FICTICIO -") or clean.startswith("Guía ficticia"):
                    continue
                if re.match(r"^Apartado\s+\d+\.", clean, re.IGNORECASE):
                    flush()
                    section = clean
                else:
                    body.append(clean)
            flush()
    return page_count, result


def _embed_documents(texts: list[str]) -> list[list[float]]:
    embeddings: list[list[float]] = []
    client = _client()
    for start in range(0, len(texts), 24):
        batch = [f"search_document: {text}" for text in texts[start:start + 24]]
        result = client.embed(model=EMBED_MODEL, input=batch)
        embeddings.extend(result.embeddings)
    return embeddings


def index_pdf(pdf_path: Path) -> dict[str, int | str]:
    pdf_path = pdf_path.resolve()
    if pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        raise ValueError("Selecciona un archivo PDF existente.")
    file_bytes = pdf_path.read_bytes()
    digest = hashlib.sha256(file_bytes).hexdigest()
    page_count, chunks = extract_chunks(pdf_path)
    if not chunks:
        raise ValueError("No se pudo extraer texto del PDF. Puede estar vacío o ser un escaneo sin OCR.")

    embeddings = _embed_documents([chunk.text for chunk in chunks])
    collection = _collection()
    collection.delete(where={"sha256": digest})
    ids = [f"{digest[:16]}-{chunk.number:05d}" for chunk in chunks]
    metadata = [
        {
            "document": pdf_path.name,
            "page": chunk.page,
            "section": chunk.section,
            "chunk": chunk.number,
            "sha256": digest,
        }
        for chunk in chunks
    ]
    collection.upsert(ids=ids, documents=[c.text for c in chunks], metadatas=metadata, embeddings=embeddings)

    init_db()
    with get_session() as session:
        document = session.scalar(select(Document).where(Document.sha256 == digest))
        if document is None:
            document = Document(
                title=pdf_path.stem.replace("_", " ").title(),
                file_name=pdf_path.name,
                sha256=digest,
                storage_path=str(pdf_path.relative_to(PROJECT_ROOT)) if pdf_path.is_relative_to(PROJECT_ROOT) else str(pdf_path),
            )
            session.add(document)
        document.page_count = page_count
        document.chroma_collection = COLLECTION_NAME
        document.indexed_at = datetime.now(UTC)
        document.active = True
        session.commit()

    return {"document": pdf_path.name, "pages": page_count, "chunks": len(chunks)}


def index_demo_pdf() -> dict[str, int | str]:
    return index_pdf(ensure_demo_pdf())


def indexed_documents() -> list[dict]:
    init_db()
    with get_session() as session:
        records = session.scalars(select(Document).where(Document.active.is_(True)).order_by(Document.title)).all()
        return [
            {"id": record.id, "title": record.title, "file_name": record.file_name,
             "pages": record.page_count, "indexed_at": record.indexed_at}
            for record in records
        ]


def retrieve(question: str, top_k: int = 4, min_similarity: float = 0.665) -> list[dict]:
    if not question.strip():
        return []
    collection = _collection()
    count = collection.count()
    if count == 0:
        return []
    embedding = _client().embed(model=EMBED_MODEL, input=f"search_query: {question.strip()}").embeddings[0]
    result = collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    matches: list[dict] = []
    for text, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        similarity = max(0.0, 1.0 - float(distance))
        if similarity < min_similarity:
            continue
        matches.append({
            "document": metadata["document"],
            "page": int(metadata["page"]),
            "section": metadata["section"],
            "text": text,
            "similarity": similarity,
        })
    return matches


def append_citations(answer: str, sources: list[dict]) -> str:
    """Append deterministic citations from retrieved metadata, never model-generated locations."""
    if not sources:
        return answer.strip()
    references = "; ".join(
        f"[{index}] {source['document']}, página {source['page']}, {source['section']}"
        for index, source in enumerate(sources, start=1)
    )
    return f"{answer.strip()}\n\nReferencias: {references}"


if __name__ == "__main__":
    print(index_demo_pdf())
