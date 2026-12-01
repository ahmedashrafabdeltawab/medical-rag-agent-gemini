"""
Export a ChromaDB collection to JSON (for inspection / sharing / verification).

ChromaDB's binary store (.sqlite3 + .bin files) cannot be uploaded through
platforms that only accept text/image formats. This script reads your LOCAL
ChromaDB and dumps the collection content (ids, documents, metadatas) to a JSON
file that CAN be uploaded anywhere.

Usage (run on YOUR machine, inside your project venv):
    python scripts/export_db.py
    # or, if your data folder differs:
    python scripts/export_db.py --path data/chroma_db --collection medical_guidelines

Output: data/chroma_db_export.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/chroma_db", help="Path to the ChromaDB persistent dir")
    parser.add_argument("--collection", default="medical_guidelines", help="Collection name")
    parser.add_argument("--out", default="data/chroma_db_export.json", help="Output JSON path")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=args.path)
    collections = [c.name for c in client.list_collections()]
    print("Collections found:", collections)
    if args.collection not in collections:
        print(f"Collection '{args.collection}' not found.")
        return

    coll = client.get_collection(name=args.collection)
    total = coll.count()
    print(f"Collection '{args.collection}' has {total} chunks.")

    data = coll.get(include=["documents", "metadatas"])
    payload = {
        "collection": args.collection,
        "count": total,
        "ids": data["ids"],
        "documents": data["documents"],
        "metadatas": data["metadatas"],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"Exported {total} chunks to {out}")


if __name__ == "__main__":
    main()
