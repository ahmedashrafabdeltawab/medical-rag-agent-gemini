import json
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter


KNOWLEDGE_BASE = Path("data/knowledge_base/guidelines.json")
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "medical_guidelines"


def load_documents():
    with open(KNOWLEDGE_BASE, "r", encoding="utf-8") as f:
        return json.load(f)


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = []

    for document in documents:
        text = document["text"]

        document_chunks = splitter.split_text(text)

        for index, chunk in enumerate(document_chunks):
            chunks.append(
                {
                    "id": f'{document["id"]}_{index}',
                    "text": chunk,
                    "source": document.get("source"),
                    "title": document.get("title"),
                    "url": document.get("url"),
                    "document_id": document["id"],
                }
            )

    return chunks


def create_vector_database(chunks):
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    ids = [chunk["id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]

    metadatas = [
        {
            "source": chunk["source"] or "",
            "title": chunk["title"] or "",
            "url": chunk["url"] or "",
            "document_id": chunk["document_id"],
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    return collection


def main():
    print("Loading medical knowledge base...")

    documents = load_documents()

    print(f"Documents loaded: {len(documents)}")

    print("Splitting documents into chunks...")

    chunks = create_chunks(documents)

    print(f"Chunks created: {len(chunks)}")

    print("Creating ChromaDB collection...")

    collection = create_vector_database(chunks)

    print()
    print("ChromaDB created successfully.")
    print(f"Collection: {collection.name}")
    print(f"Stored chunks: {collection.count()}")


if __name__ == "__main__":
    main()