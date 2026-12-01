"""
Rebuild / verify the persistent ChromaDB for the Medical AI Agent.

This script is intentionally simple. It is NOT the core retrieval path used at
runtime (that lives in ``src/rag.py``). It exists so the persistent vector
store can be recreated deterministically from the same source that produced the
original database:

    data/knowledge_base/guidelines.json  ->  data/chroma_db  (collection "medical_guidelines")

It uses the SAME local embedding model that was used originally
(Chroma's default ``all-MiniLM-L6-v2``), so a rebuilt store is drop-in
compatible with the retrieval code.

Usage:
    python scripts/build_db.py

The script is safe to re-run: it recreates the collection if it does not
already exist, and resets it if it does (so results are reproducible).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = ROOT / "data" / "knowledge_base" / "guidelines.json"
CHROMA_PATH = ROOT / "data" / "chroma_db"
COLLECTION_NAME = "medical_guidelines"

# Text splitting settings. These reproduce a chunked corpus comparable to the
# original (RecursiveCharacterTextSplitter). Values are chosen so that each
# chunk is a self-contained, retrievable passage.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_documents() -> list[dict]:
    with open(KB_PATH, "r", encoding="utf-8") as fh:
        docs = json.load(fh)
    if not isinstance(docs, list):
        raise ValueError("guidelines.json should contain a list of documents.")
    return docs


def chunk_documents(docs: list[dict]) -> tuple[list[str], list[dict]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    texts: list[str] = []
    metadatas: list[dict] = []
    for doc in docs:
        chunks = splitter.split_text(doc.get("text", ""))
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            texts.append(chunk)
            metadatas.append(
                {
                    "doc_id": doc.get("id", ""),
                    "source": doc.get("source", ""),
                    "url": doc.get("url", ""),
                    "chunk_index": i,
                    # A short human label for display purposes only.
                    "label": (doc.get("title") or "").strip() or f"{doc.get('source','')} doc",
                }
            )
    return texts, metadatas


def main() -> None:
    if not KB_PATH.exists():
        sys.exit(f"Knowledge base not found: {KB_PATH}")

    docs = load_documents()
    texts, metadatas = chunk_documents(docs)
    print(f"Loaded {len(docs)} documents -> {len(texts)} chunks")

    # Chroma 1.x stores the HNSW index inside the collection's own folder.
    # get_or_create + reset on an existing collection keeps the build idempotent.
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"Collection '{COLLECTION_NAME}' already exists. Recreating it...")
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(name=COLLECTION_NAME)

    # Add in batches to keep memory reasonable.
    batch = 64
    for start in range(0, len(texts), batch):
        end = min(start + batch, len(texts))
        ids = [f"{metadatas[i]['doc_id']}-{metadatas[i]['chunk_index']}" for i in range(start, end)]
        collection.add(
            ids=ids,
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  indexed {end}/{len(texts)}")

    print(f"\nDone. Collection '{COLLECTION_NAME}' now contains {collection.count()} chunks.")
    print(f"Vector store location: {CHROMA_PATH}")


if __name__ == "__main__":
    main()
