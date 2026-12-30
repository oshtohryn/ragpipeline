"""LLM client for the local llama-server (OpenAI-compatible)."""
import json
import time

from ragpipeline.config import Config
from ragpipeline.models import Classification
from ragpipeline.utils import is_local_url

VALID_KINDS = {"argument", "quote", "concept", "figure", "filler"}
MAX_ATTEMPTS = 3


def _safe_http_client(base_url: str):
    """httpx client for the LLM endpoint. SSL verification is skipped only
    for local/private hosts (plain-http llama-server, broken dev cert
    stores); a public https endpoint keeps default verification."""
    try:
        import httpx
    except ImportError:
        return None
    if is_local_url(base_url):
        return httpx.Client(verify=False)
    return httpx.Client()


class LLMClient:
    def __init__(self, config: Config, transport=None):
        self.config = config
        if transport is None:
            from openai import OpenAI
            transport = OpenAI(base_url=config.llm_url, api_key="not-needed",
                               http_client=_safe_http_client(config.llm_url))
        self._transport = transport
        # cumulative call metrics for the run (surfaced as stage badges:
        # calls, wall seconds, completion tokens, tokens/second)
        self.stats = {"calls": 0, "seconds": 0.0,
                      "prompt_tokens": 0, "completion_tokens": 0}

    def stats_summary(self) -> dict:
        """Compact metrics dict for event emission; empty before the first
        call so cached/skipped stages emit nothing misleading."""
        s = self.stats
        if not s["calls"]:
            return {}
        secs = s["seconds"]
        return {"calls": s["calls"], "llm_s": round(secs, 1),
                "tokps": round(s["completion_tokens"] / secs) if secs > 0 else 0}

    def chat_json(self, system: str, user: str, max_tokens: int = 300) -> dict:
        kwargs = dict(
            model=self.config.llm_model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        last_err = None
        for attempt in range(MAX_ATTEMPTS):
            t0 = time.perf_counter()
            try:
                resp = self._transport.chat.completions.create(**kwargs)
            except Exception as e:  # transient network/server errors
                last_err = e
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(1.0 * (attempt + 1))
                continue
            # a completed HTTP response counts as one call even when the
            # JSON below fails to parse — the tokens were spent anyway
            self.stats["calls"] += 1
            self.stats["seconds"] += time.perf_counter() - t0
            usage = getattr(resp, "usage", None)
            if usage is not None:
                self.stats["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
                self.stats["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
            content = resp.choices[0].message.content or ""
            return _extract_json(content)
        if last_err is not None:
            raise last_err
        raise RuntimeError("LLM request failed with no captured error")


def _extract_json(content: str):
    """Pull the first JSON object or array out of a model response (may
    have stray text or code fences around it). Batched classify prompts
    expect arrays; single-passage prompts expect objects."""
    content = content.strip()
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:]
    # raw_decode parses the FIRST complete JSON value and ignores trailing
    # text — live servers sometimes append a second document or prose,
    # which slice-based parsing reads as "Extra data"
    dec = json.JSONDecoder()
    starts = sorted(i for i in (content.find("["), content.find("{")) if i >= 0)
    for i in starts:
        try:
            val, _ = dec.raw_decode(content[i:])
            return val
        except ValueError:
            continue
    return json.loads(content)


def parse_classification(payload, chunk_id: str) -> Classification:
    """Tolerant parse: missing/garbage fields fall back to neutral values."""
    kind = "concept"
    score = 0.5
    summary = ""
    if isinstance(payload, dict):
        k = payload.get("kind")
        if isinstance(k, str) and k.lower() in VALID_KINDS:
            kind = k.lower()
        try:
            score = float(payload.get("score", 0.5))
        except (TypeError, ValueError):
            score = 0.5
        s = payload.get("summary")
        if isinstance(s, str):
            summary = s.strip()
    return Classification(chunk_id=chunk_id, kind=kind,
                          score=max(0.0, min(1.0, score)), summary=summary)
