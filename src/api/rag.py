import logging

from chromadb.errors import ChromaError
from fastapi import APIRouter, HTTPException

from src.rag.generation import (
    GenerationError,
    OllamaGenerator,
    RAGResponse,
    SearchRequest,
    answer_question,
)
from src.rag.retrieval import DocumentStore, SearchHit


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Knowledge Base"])


@router.post(
    "/documents/search",
    response_model=list[SearchHit],
    summary="Search technical documentation",
)
def search_documents(
    request: SearchRequest,
) -> list[SearchHit]:
    try:
        store = DocumentStore()

        return store.search(
            query=request.query,
            machine_model=request.machine_model,
            error_code=request.error_code,
            top_k=request.top_k,
        )

    except (RuntimeError, ValueError, ChromaError) as exc:
        logger.exception("Document retrieval failed")

        raise HTTPException(
            status_code=503,
            detail="Document search temporarily unavailable",
        ) from exc


@router.post(
    "/rag/answer",
    response_model=RAGResponse,
    summary="Generate an answer grounded in technical documentation",
)
def generate_answer(
    request: SearchRequest,
) -> RAGResponse:
    try:
        return answer_question(
            request,
            DocumentStore(),
            OllamaGenerator(),
        )

    except GenerationError as exc:
        logger.exception("Answer generation failed")

        raise HTTPException(
            status_code=502,
            detail="LLM generation failed",
        ) from exc

    except (RuntimeError, ValueError, ChromaError, OSError) as exc:
        logger.exception("RAG service failed")

        raise HTTPException(
            status_code=503,
            detail="RAG service temporarily unavailable",
        ) from exc