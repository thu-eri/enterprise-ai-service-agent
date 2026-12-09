import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import rag
from src.api.main import create_app
from src.rag.documents import DocumentChunk
from src.rag.generation import (
    GeneratedAnswer,
    GenerationError,
    OllamaGenerator,
)
from src.rag.retrieval import SearchHit


SOURCE_ID = "MAN-AX-200:E104"


class FakeDocumentStore:
    def search(
        self,
        query,
        machine_model=None,
        error_code=None,
        top_k=3,
    ):
        if error_code == "E999":
            return []

        return [
            SearchHit(
                chunk=DocumentChunk(
                    chunk_id=SOURCE_ID,
                    document_id="MAN-AX-200",
                    machine_model="AX-200",
                    error_code="E104",
                    revision="1.0",
                    title="Spindle Overtemperature",
                    source="AX-200.md",
                    text="Possible cause: Restricted coolant flow.",
                ),
                distance=0.1,
                similarity=0.9,
            )
        ]


class FakeGenerator:
    model = "qwen3:8b"

    def __init__(self):
        self.calls = 0
        self.error = None

        self.result = GeneratedAnswer(
            status="answered",
            answer="Restricted coolant flow is a possible cause.",
            citations=[SOURCE_ID],
        )

    def generate(self, question, hits):
        self.calls += 1

        if self.error:
            raise self.error

        return self.result


@pytest.fixture
def generator():
    return FakeGenerator()


@pytest.fixture
def client(monkeypatch, generator):
    monkeypatch.setattr(
        rag,
        "DocumentStore",
        FakeDocumentStore,
    )

    monkeypatch.setattr(
        rag,
        "OllamaGenerator",
        lambda: generator,
    )

    with TestClient(create_app()) as test_client:
        yield test_client


def test_document_search(client):
    response = client.post(
        "/documents/search",
        json={
            "query": "Spindle overheating",
            "machine_model": "AX-200",
        },
    )

    assert response.status_code == 200
    assert response.json()[0]["chunk"]["chunk_id"] == SOURCE_ID


def test_grounded_answer(client):
    response = client.post(
        "/rag/answer",
        json={
            "query": "What causes E104?",
            "machine_model": "AX-200",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "answered"
    assert result["sources"][0]["chunk"]["chunk_id"] == SOURCE_ID
    assert result["prompt_version"] == "rag_v1"
    assert result["latency_ms"] >= 0


def test_missing_machine_model(client, generator):
    response = client.post(
        "/rag/answer",
        json={"query": "What does E104 mean?"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "clarification_required"
    assert generator.calls == 0


def test_unknown_error_code(client, generator):
    response = client.post(
        "/rag/answer",
        json={
            "query": "What does E999 mean?",
            "machine_model": "AX-200",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_information"
    assert response.json()["sources"] == []
    assert generator.calls == 0


def test_unknown_citation_is_rejected(client, generator):
    generator.result.citations = [
        "MAN-UNKNOWN:E999"
    ]

    response = client.post(
        "/rag/answer",
        json={
            "query": "What causes E104?",
            "machine_model": "AX-200",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_information"
    assert response.json()["sources"] == []


def test_answer_without_citations_is_rejected(
    client,
    generator,
):
    generator.result.citations = []

    response = client.post(
        "/rag/answer",
        json={
            "query": "What causes E104?",
            "machine_model": "AX-200",
        },
    )

    assert response.json()["status"] == "insufficient_information"


def test_conflicting_error_codes(client, generator):
    response = client.post(
        "/rag/answer",
        json={
            "query": "What does E104 mean?",
            "machine_model": "AX-200",
            "error_code": "E207",
        },
    )

    assert response.json()["status"] == "clarification_required"
    assert generator.calls == 0


def test_invalid_search_request(client):
    response = client.post(
        "/documents/search",
        json={
            "query": "",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_generation_failure_returns_502(
    client,
    generator,
):
    generator.error = GenerationError(
        "Generation failed"
    )

    response = client.post(
        "/rag/answer",
        json={
            "query": "What causes E104?",
            "machine_model": "AX-200",
        },
    )

    assert response.status_code == 502


def test_ollama_structured_output(monkeypatch):
    captured = {}

    def fake_post(url, *, json, timeout):
        captured.update(json)

        content = GeneratedAnswer(
            status="answered",
            answer="Restricted coolant flow is possible.",
            citations=[SOURCE_ID],
        ).model_dump_json()

        return httpx.Response(
            200,
            json={
                "message": {
                    "content": content,
                }
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    service = OllamaGenerator()

    result = service.generate(
        "What causes E104?",
        FakeDocumentStore().search("E104"),
    )

    assert result.status == "answered"
    assert result.citations == [SOURCE_ID]

    assert captured["format"] == (
        GeneratedAnswer.model_json_schema()
    )

    assert captured["options"]["temperature"] == 0.0

    user_message = json.loads(
        captured["messages"][1]["content"]
    )

    assert user_message["evidence"][0]["chunk_id"] == SOURCE_ID