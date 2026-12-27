"""LLM client for the local llama-server (OpenAI-compatible)."""
import json
import time

from ragpipeline.config import Config
from ragpipeline.models import Classification

VALID_KINDS = {"argument", "quote", "concept", "figure", "filler"}
MAX_ATTEMPTS = 3


def _safe_http_client():
    """httpx client that skips SSL verification (local http endpoint)."""
    try:
        import httpx
        return httpx.Client(verify=False)
    except ImportError:
        return None


class LLMClient:
    def __init__(self, config: Config, transport=None):
        self.config = config
        if transport is None:
            from openai import OpenAI
            # local llama-server is plain http; verify=False also avoids a
            # broken Anaconda SSL cert store on this machine
            transport = OpenAI(base_url=config.llm_url, api_key="not-needed",
                               http_client=_safe_http_client())
        self._transport = transport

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
            try:
                resp = self._transport.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                return _extract_json(content)
            except Exception as e:  # transient network/server errors
                last_err = e
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(1.0 * (attempt + 1))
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
