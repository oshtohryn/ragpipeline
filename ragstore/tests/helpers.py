"""Shared test helpers for the ragstore suite.

`Fake8` is an 8-dim deterministic embedder; model_name "fake" matches the
pipeline's test-embedder convention so store_records infers an 8-dim schema.
"""
import hashlib


class Fake8:
    model_name = "fake"

    def embed(self, texts):
        out = []
        for t in texts:
            h = hashlib.sha1(t.encode("utf-8")).digest()
            out.append([b / 255.0 for b in h[:8]])
        return out
