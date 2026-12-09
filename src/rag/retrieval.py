import argparse
import json
from pathlib import Path

import chromadb
from pydantic import BaseModel

from src.models import MachineModel
from src.rag.documents import MANUALS_DIR, DocumentChunk, load_chunks
from src.rag.embeddings import OllamaEmbeddingService


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTOR_DB_PATH = PROJECT_ROOT / "outputs" / "chroma"
COLLECTION_NAME = "technical_manuals"


class SearchHit(BaseModel):
    chunk: DocumentChunk
    distance: float
    similarity: float


class DocumentStore:
    def __init__(
        self,
        db_path: Path = VECTOR_DB_PATH,
        embedding_service=None,
        client=None,
        collection_name: str = COLLECTION_NAME,
    ):
        self.embedding_service = (
            embedding_service or OllamaEmbeddingService()
        )

        self.client = (
            client
            if client is not None
            else chromadb.PersistentClient(path=str(db_path))
        )

        self.collection_name = collection_name

    def index_documents(
        self,
        manuals_dir: Path = MANUALS_DIR,
    ) -> int:
        chunks = load_chunks(manuals_dir)
        texts = [chunk.text for chunk in chunks]

        embeddings = self.embedding_service.embed_documents(texts)

        collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            configuration={
                "hnsw": {"space": "cosine"}
            },
            metadata={
                "embedding_model": self.embedding_service.model
            },
        )

        self._validate_embedding_model(collection)

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        collection.upsert(
            ids=chunk_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                chunk.metadata() for chunk in chunks
            ],
        )

        existing_ids = set(collection.get(include=[])["ids"])
        obsolete_ids = existing_ids - set(chunk_ids)

        if obsolete_ids:
            collection.delete(ids=sorted(obsolete_ids))

        print(f"Collection: {self.collection_name}")
        print(f"Embedding model: {self.embedding_service.model}")
        print(f"Embedding dimensions: {len(embeddings[0])}")
        print(f"Indexed chunks: {collection.count()}")

        return collection.count()

    def search(
        self,
        query: str,
        machine_model: MachineModel | None = None,
        error_code: str | None = None,
        top_k: int = 3,
    ) -> list[SearchHit]:
        if not query.strip():
            raise ValueError("Search query must not be empty")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        collection = self.client.get_collection(
            name=self.collection_name,
            embedding_function=None,
        )

        self._validate_embedding_model(collection)

        if collection.count() == 0:
            return []

        filters = []

        if machine_model is not None:
            filters.append(
                {"machine_model": {"$eq": machine_model}}
            )

        if error_code is not None:
            filters.append(
                {"error_code": {"$eq": error_code.strip().upper()}}
            )

        where = None

        if len(filters) == 1:
            where = filters[0]
        elif len(filters) > 1:
            where = {"$and": filters}

        query_embedding = self.embedding_service.embed_query(query)

        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits = []

        for chunk_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            chunk = DocumentChunk.model_validate(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    **metadata,
                }
            )

            hits.append(
                SearchHit(
                    chunk=chunk,
                    distance=float(distance),
                    similarity=1.0 - float(distance),
                )
            )

        return hits

    def _validate_embedding_model(self, collection) -> None:
        metadata = collection.metadata or {}
        indexed_model = metadata.get("embedding_model")

        if indexed_model != self.embedding_service.model:
            raise RuntimeError(
                "Embedding model does not match the document index. "
                "Rebuild the index using the configured model."
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index and search technical manuals"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser("index")

    search_parser = commands.add_parser("search")

    search_parser.add_argument("--query", required=True)
    search_parser.add_argument(
        "--model",
        choices=["AX-200", "HP-400", "RC-600"],
    )
    search_parser.add_argument("--error-code")
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    args = parser.parse_args()
    store = DocumentStore()

    if args.command == "index":
        store.index_documents()
        return

    hits = store.search(
        query=args.query,
        machine_model=args.model,
        error_code=args.error_code,
        top_k=args.top_k,
    )

    print(
        json.dumps(
            [hit.model_dump(mode="json") for hit in hits],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()