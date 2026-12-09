import os

import httpx


class OllamaEmbeddingService:
    def __init__(
        self,
        base_url: str | None = None,
        model: str = "nomic-embed-text:v1.5",
        timeout: float = 120.0,
    ):
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434"
        ).rstrip("/")

        self.model = model
        self.timeout = timeout

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        inputs = [
            f"search_document: {text}"
            for text in texts
        ]

        return self._embed(inputs)

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Search query must not be empty")

        return self._embed(
            [f"search_query: {query.strip()}"]
        )[0]

    def _embed(
        self,
        inputs: list[str],
    ) -> list[list[float]]:
        try:
            response = httpx.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": inputs,
                    "truncate": False,
                },
                timeout=self.timeout,
            )

            response.raise_for_status()

        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama embedding request failed: {exc}"
            ) from exc

        try:
            embeddings = response.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "Invalid embedding response from Ollama"
            ) from exc

        if (
            not isinstance(embeddings, list)
            or len(embeddings) != len(inputs)
            or any(
                not isinstance(vector, list) or not vector
                for vector in embeddings
            )
        ):
            raise RuntimeError(
                "Ollama returned an unexpected embedding result"
            )

        return embeddings


if __name__ == "__main__":
    service = OllamaEmbeddingService()

    vector = service.embed_query(
        "My spindle is overheating."
    )

    print(f"Model: {service.model}")
    print(f"Dimensions: {len(vector)}")
    print(f"First 10 values: {vector[:10]}")