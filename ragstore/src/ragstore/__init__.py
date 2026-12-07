"""ragstore: light read-only SDK for ragpipeline LanceDB stores.

Core deps: lancedb, pyarrow, httpx. No torch, no Prefect, no LangChain.
"""
from .errors import (EmbedError, EmbeddingDimensionError, RagStoreError,
                     StoreError)
from .records import Figure, Record
from .store import Store, open_store

__all__ = [
    "EmbedError",
    "EmbeddingDimensionError",
    "Figure",
    "RagStoreError",
    "Record",
    "Store",
    "StoreError",
    "open_store",
]