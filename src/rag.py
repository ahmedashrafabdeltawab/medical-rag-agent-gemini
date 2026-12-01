"""
RAG retrieval layer backed by the persistent ChromaDB collection.

This is the WORKING retrieval implementation that was verified against the
existing database. It is intentionally kept simple and is NOT rebuilt.

The core entry point ``search(query, k=3)`` is preserved exactly as it was
validated (it returns the list of retrieved chunk documents).

We additionally expose ``retrieve(...)`` which returns the chunk text together
with its metadata and distance so that the agent / evaluation layer can compute
an evidence-based confidence signal (see guardrails.py).
"""
from __future__ import annotations

from typing import Any

import chromadb

from . import config

CHROMA_PATH = str(config.CHROMA_PATH)
COLLECTION_NAME = config.COLLECTION_NAME


def get_collection():
    """Open the persistent ChromaDB client and return the medical collection."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def search(query: str, k: int = 3) -> list[str]:
    """
    Original, verified retrieval function.

    Returns the top-``k`` retrieved chunk texts for ``query``.
    """
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=k)
    return results["documents"][0]


def retrieve(query: str, k: int = None) -> list[dict[str, Any]]:
    """
    Retrieval that also returns metadata + distance, for the agent pipeline.

    Returns a list of dicts, each with:
        text       - the retrieved chunk
        id         - chunk id
        doc_id     - originating knowledge-base document
        source     - guideline source
        url        - source url
        distance   - ChromaDB L2 distance (lower = more relevant)
    """
    k = k or config.DEFAULT_K
    collection = get_collection()
    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    ids = results["ids"][0]

    out: list[dict[str, Any]] = []
    for i, text in enumerate(docs):
        meta = metas[i] or {}
        out.append(
            {
                "text": text,
                "id": ids[i],
                "doc_id": meta.get("doc_id", ""),
                "source": meta.get("source", ""),
                "url": meta.get("url", ""),
                "label": meta.get("label", ""),
                "distance": float(dists[i]) if dists else None,
            }
        )
    return out


if __name__ == "__main__":
    import json

    q = "What are the recommendations for breast cancer treatment?"
    print(f"Query: {q}\n")
    for i, chunk in enumerate(search(q, k=3), 1):
        print(f"--- Result {i} ---")
        print(chunk[:600])
        print()
    print("\n--- structured retrieve() ---")
    print(json.dumps(retrieve(q, k=2), indent=2, default=str)[:800])
