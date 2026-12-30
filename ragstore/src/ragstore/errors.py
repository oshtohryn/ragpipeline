"""Error taxonomy for ragstore. One family, no bare exceptions."""


class RagStoreError(Exception):
    """Base for all ragstore errors."""


class StoreError(RagStoreError):
    """Missing/ambiguous store, or a store that cannot be searched."""


class EmbeddingDimensionError(RagStoreError):
    """Embedder produced vectors with the wrong dimensionality."""

    def __init__(self, expected: int, actual: int):
        super().__init__(
            f"embedding dimension mismatch: store expects {expected}-dim "
            f"vectors, embedder returned {actual}-dim"
        )
        self.expected = expected
        self.actual = actual


class EmbedError(RagStoreError):
    """Embedding endpoint failure (HTTP or payload)."""
