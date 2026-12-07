"""OpenAI-compatible /v1/embeddings client for query embedding.

Works with Ollama (http://127.0.0.1:11434/v1), a second llama-server, or
any service implementing the same shape. No ML deps.
"""
import httpx

from .errors import EmbedError


class HttpEmbedder:
    """Embeds texts via an OpenAI-compatible embeddings endpoint.

    `client` is injectable for tests (httpx.MockTransport). HTTP status
    errors raise immediately; connection errors are retried once.
    """

    def __init__(self, base_url: str, model: str, timeout: float = 30.0,
                 client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = client or httpx.Client(timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self.model, "input": texts}
        last_err = None
        for attempt in range(2):  # one retry on connection errors only
            try:
                resp = self._client.post(f"{self.base_url}/embeddings",
                                         json=payload)
                resp.raise_for_status()
                break
            except httpx.HTTPStatusError as exc:
                raise EmbedError(
                    f"embeddings endpoint returned {exc.response.status_code}"
                ) from exc
            except httpx.TransportError as exc:
                last_err = exc
        else:
            raise EmbedError(f"embeddings endpoint unreachable: {last_err}")

        try:
            data = resp.json()["data"]
            data = sorted(data, key=lambda d: d["index"])
            return [list(map(float, d["embedding"])) for d in data]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbedError(f"unexpected embeddings response: {exc}") from exc