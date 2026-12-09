import json
import os
import re
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.models import MachineModel
from src.rag.retrieval import DocumentStore, SearchHit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_v1.txt"
PROMPT_VERSION = "rag_v1"


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    query: str = Field(min_length=1, max_length=2000)
    machine_model: MachineModel | None = None
    error_code: str | None = Field(
        default=None,
        pattern=r"^[Ee]\d+$",
        max_length=16,
    )
    top_k: int = Field(default=3, ge=1, le=10)


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_information"]
    answer: str = Field(min_length=1)
    citations: list[str]


class RAGResponse(BaseModel):
    status: Literal[
        "answered",
        "insufficient_information",
        "clarification_required",
    ]
    answer: str
    sources: list[SearchHit]
    model: str
    prompt_version: str
    latency_ms: float = Field(ge=0)


class GenerationError(RuntimeError):
    pass


class OllamaGenerator:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        prompt_path: Path = PROMPT_PATH,
        timeout: float = 180.0,
    ):
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434"
        ).rstrip("/")

        self.model = (
            model
            or os.getenv("OLLAMA_CHAT_MODEL")
            or "qwen3:8b"
        )

        self.prompt_path = prompt_path
        self.timeout = timeout

    def generate(
        self,
        question: str,
        hits: list[SearchHit],
    ) -> GeneratedAnswer:
        system_prompt = self.prompt_path.read_text(
            encoding="utf-8"
        )

        schema = GeneratedAnswer.model_json_schema()

        evidence = [
            {
                "chunk_id": hit.chunk.chunk_id,
                "document_id": hit.chunk.document_id,
                "machine_model": hit.chunk.machine_model,
                "text": hit.chunk.text,
            }
            for hit in hits
        ]

        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0.0,
                "num_ctx": 4096,
                "num_predict": 768,
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        system_prompt
                        + "\nResponse schema:\n"
                        + json.dumps(schema)
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "evidence": evidence,
                        }
                    ),
                },
            ],
        }

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

        except httpx.HTTPError as exc:
            raise GenerationError(
                "Ollama generation request failed"
            ) from exc

        try:
            content = response.json()["message"]["content"]

            return GeneratedAnswer.model_validate_json(
                content
            )

        except (ValueError, KeyError, TypeError) as exc:
            raise GenerationError(
                "Invalid structured response from Ollama"
            ) from exc


def answer_question(
    request: SearchRequest,
    store: DocumentStore,
    generator: OllamaGenerator,
) -> RAGResponse:
    from time import perf_counter

    started = perf_counter()

    def respond(
        status,
        answer,
        sources=None,
    ) -> RAGResponse:
        return RAGResponse(
            status=status,
            answer=answer,
            sources=sources or [],
            model=generator.model,
            prompt_version=PROMPT_VERSION,
            latency_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )

    if request.machine_model is None:
        return respond(
            "clarification_required",
            "Please specify the machine model.",
        )

    codes = set(
        re.findall(
            r"\bE\d+\b",
            request.query.upper(),
        )
    )

    if request.error_code:
        codes.add(request.error_code.upper())

    if len(codes) > 1:
        return respond(
            "clarification_required",
            "Please specify a single error code.",
        )

    error_code = next(iter(codes), None)

    hits = store.search(
        query=request.query,
        machine_model=request.machine_model,
        error_code=error_code,
        top_k=request.top_k,
    )

    if not hits:
        return respond(
            "insufficient_information",
            "No matching technical documentation was found.",
        )

    generated = generator.generate(
        request.query,
        hits,
    )

    if generated.status == "insufficient_information":
        return respond(
            "insufficient_information",
            "The available documentation is insufficient "
            "to answer the question reliably.",
        )

    available_sources = {
        hit.chunk.chunk_id: hit
        for hit in hits
    }

    citations = list(
        dict.fromkeys(generated.citations)
    )

    if (
        not citations
        or any(
            citation not in available_sources
            for citation in citations
        )
    ):
        return respond(
            "insufficient_information",
            "The generated answer could not be verified "
            "against the retrieved source references.",
        )

    return respond(
        "answered",
        generated.answer,
        [
            available_sources[citation]
            for citation in citations
        ],
    )