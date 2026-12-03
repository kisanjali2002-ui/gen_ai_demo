"""Document loading, chunking, and ChromaDB retrieval."""

from pathlib import Path

import chromadb
from pypdf import PdfReader

from embeddings import EmbeddingService


class DocumentStore:
    def __init__(self, chroma_dir: Path, embedding_service: EmbeddingService):
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name="chatbot_documents",
            metadata={"hnsw:space": "cosine"},
        )
        self.embeddings = embedding_service

    @staticmethod
    def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        text = " ".join(text.split())
        if not text:
            return []

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
        return chunks

    @staticmethod
    def read_document(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            pages = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
            return "\n".join(pages)
        if suffix == ".txt":
            return path.read_text(encoding="utf-8")
        raise ValueError("Only .pdf and .txt files are supported.")

    def add_document(self, path: Path, chunk_size: int, overlap: int) -> int:
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        text = self.read_document(path)
        chunks = self.chunk_text(text, chunk_size, overlap)
        if not chunks:
            raise ValueError("The document contains no readable text.")

        vectors = self.embeddings.embed(chunks)
        ids = [f"{path.name}-{index}" for index in range(len(chunks))]

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=vectors,
            metadatas=[{"source": path.name, "chunk": index} for index in range(len(chunks))],
        )
        return len(chunks)

    def search(self, query: str, top_k: int) -> list[dict]:
        if self.collection.count() == 0:
            return []

        query_vector = self.embeddings.embed([query])[0]
        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count()),
        )

        matches = []
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for document, metadata, distance in zip(documents, metadatas, distances):
            matches.append(
                {
                    "text": document,
                    "source": metadata.get("source", "unknown"),
                    "distance": distance,
                }
            )
        return matches
