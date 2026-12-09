from uuid import uuid4

import chromadb
import httpx
import pytest

from src.generate_data import generate_data
from src.rag.documents import load_chunks
from src.rag.embeddings import OllamaEmbeddingService
from src.rag.retrieval import DocumentStore


class TestEmbeddingService:
    __test__ = False
    model = "test-embedding-model"

    def embed_documents(self, texts):
        vectors = []

        for text in texts:
            if "Error E104: Spindle Overtemperature" in text:
                vectors.append([1.0, 0.0, 0.0])
            elif "Error E104: Hydraulic Pressure Deviation" in text:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])

        return vectors

    def embed_query(self, query):
        if "spindle" in query.lower():
            return [1.0, 0.0, 0.0]

        if "hydraulic" in query.lower():
            return [0.0, 1.0, 0.0]

        return [0.0, 0.0, 1.0]


@pytest.fixture
def manuals_dir(tmp_path):
    generate_data(tmp_path)
    return tmp_path / "manuals"


@pytest.fixture
def store(manuals_dir):
    client = chromadb.EphemeralClient()
    collection_name = f"test-{uuid4().hex}"

    document_store = DocumentStore(
        embedding_service=TestEmbeddingService(),
        client=client,
        collection_name=collection_name,
    )

    document_store.index_documents(manuals_dir)

    yield document_store

    client.delete_collection(collection_name)


def test_document_chunking(manuals_dir):
    chunks = load_chunks(manuals_dir)

    assert len(chunks) == 9
    assert len({chunk.chunk_id for chunk in chunks}) == 9

    chunk = next(
        item for item in chunks
        if item.chunk_id == "MAN-AX-200:E104"
    )

    assert chunk.machine_model == "AX-200"
    assert chunk.error_code == "E104"
    assert chunk.source == "AX-200.md"
    assert "Restricted coolant flow" in chunk.text


def test_duplicate_chunks_are_rejected(manuals_dir):
    original = manuals_dir / "AX-200.md"
    duplicate = manuals_dir / "duplicate.md"

    duplicate.write_text(
        original.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_chunks(manuals_dir)


def test_embedding_request_prefixes(monkeypatch):
    requests = []

    def fake_post(url, *, json, timeout):
        requests.append(json)

        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [1.0, 0.0, 0.0]
                    for _ in json["input"]
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    service = OllamaEmbeddingService()

    service.embed_documents(["Technical manual"])
    service.embed_query("Machine overheating")

    assert requests[0]["input"] == [
        "search_document: Technical manual"
    ]

    assert requests[1]["input"] == [
        "search_query: Machine overheating"
    ]

    assert requests[0]["truncate"] is False


def test_embedding_service_handles_connection_error(monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "post", fake_post)

    service = OllamaEmbeddingService()

    with pytest.raises(
        RuntimeError,
        match="Ollama embedding request failed",
    ):
        service.embed_query("Machine overheating")


def test_repeated_indexing_does_not_create_duplicates(
    store,
    manuals_dir,
):
    assert store.index_documents(manuals_dir) == 9
    assert store.index_documents(manuals_dir) == 9


def test_vector_search_ranking(store):
    hits = store.search(
        "Spindle overheating",
        top_k=1,
    )

    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "MAN-AX-200:E104"
    assert hits[0].similarity == pytest.approx(1.0)


def test_metadata_filtering(store):
    hits = store.search(
        "What does error E104 mean?",
        machine_model="HP-400",
        error_code="E104",
        top_k=3,
    )

    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "MAN-HP-400:E104"


def test_unknown_error_code_returns_no_results(store):
    hits = store.search(
        "Unknown error",
        machine_model="AX-200",
        error_code="E999",
    )

    assert hits == []