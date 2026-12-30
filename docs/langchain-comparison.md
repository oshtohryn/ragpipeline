# ragpipeline vs LangChain — comparison and llama-server mapping

Companion doc: [langchain-findings.md](langchain-findings.md) (LangChain
ecosystem research). This doc maps every LangChain abstraction onto the
equivalent in `ragpipeline`, states where we deliberately differ, and gives
the concrete recipe for running llama-server (Qwen4-35B-A3B-Q4_K_M) behind
LangChain-style interfaces if we ever adopt it.

## 1. Concept-by-concept mapping

| LangChain abstraction | Our equivalent | Status / notes |
|---|---|---|
| `Document` (page_content + metadata) | `models.Page`, `models.Chunk`, `models.Record` | Same idea; we carry richer typed metadata (page range, heading, figure_id, source, collected_at) instead of an open metadata dict. |
| Document loaders (`BaseLoader.load/lazy_load`) | `ragpipeline/fetchers/` (`url`, `sitemap`) + `stages/parse.py` (PyMuPDF) | We implement the same contract (fetch → Document list). Notable: LangChain deprecated its own PyMuPDF/PyPDF loaders into unmaintained `langchain-community`; our direct-PyMuPDF path is effectively "the community package, kept in-house". For layout-heavy books, LangChain's maintained answer is Docling/Unstructured — a candidate upgrade if we ever need OCR/tables/figures-from-layout. |
| Text splitters (`RecursiveCharacterTextSplitter`) | `stages/chunk.py` | Same strategy in miniature: paragraph-accumulating recursive splitter, ~900 tokens target, 150-token overlap (≈17 %, inside LangChain's recommended 10–20 % band). Differences: we size by heuristic chars/token instead of tiktoken, and we carry heading/page metadata natively (LangChain keeps it in the `metadata` dict — same effect). Structure-aware splitting is implemented: `chunk_document` splits on ATX headings and keeps a heading-path stack; `small_to_big` regroups into ~300-token children under ~1500-token parents. |
| Speech-to-text loaders (Whisper) | `fetchers/video.py` + faster-whisper | langchain-community ships a Whisper loader; ours calls faster-whisper directly behind an injectable callable so tests need neither wheel nor weights. The proofread verify pass (`stages/verify.py`) has no LangChain equivalent — a medallion-style quality loop, not a retriever concern. |
| Chat models (`BaseChatModel`) | `llm.py LLMClient` | Thin `httpx` client against the OpenAI-compatible API — exactly what `ChatOpenAI(base_url=...)` wraps. We add `chat_template_kwargs: {"enable_thinking": False}` via `extra_body` (Qwen-specific; LangChain passes this through `model_kwargs`/`extra_body` too). Retries: ours = explicit retry loop + transport injection for tests; LangChain = per-integration defaults. |
| Structured output (`with_structured_output`) | `llm.chat_json` + `parse_classification` + `_extract_json` | Same pattern as LangChain's **ToolStrategy** fallback (local servers usually lack native schema enforcement) plus `OutputFixingParser`-style lenient extraction (markdown fences, leading prose, trailing text). We parse to dataclasses by hand instead of Pydantic validation — equivalent, less machinery. |
| Embeddings (`Embeddings`) | `store.Embedder` (sentence-transformers `bge-m3`, 1024-d) | Same interface contract (embed texts → vectors). bge-m3 is multilingual and dimension-stable; matches LangChain's guidance to pin one embedder + dimension per index. |
| Vector store (`VectorStore`) | `store.py` over **LanceDB** | We use the same engine LangChain's `lancedb` integration targets (native hybrid search + reranker). Ours is a ~200-line module with `store_records`/`search`, one store per source slug, typed `Record` rows. `as_retriever()` adapter ships in ragstore; filters are a whitelisted `=`/`IN` subset (not the full DSL); MMR researched and deferred — single-source recall is already 0.875–1.0 at k=8. |
| Retriever / RAG architectures | `store.search(k)` + CLI `search` | We are 2-Step-RAG only (retrieve → caller uses result). Cross-encoder reranking ships (`rerank_model`, measured above); no agentic RAG or tool-calling loop — deliberate. Intentional: this repo is the ingestion + storage half; consumers do their own generation. |
| Orchestration (Prefect in our case; LangGraph in LC-land) | Prefect 3 flows + JSON stage checkpoints | Problem is the same as LangGraph checkpointing: resumable, staged, observable pipelines. Prefect gives runs/logs/progress for free in-process; LangGraph would only matter if we added agent loops or HITL. |
| Middleware (logging, guardrails, retries, PII) | `logging_setup.py`, `guardrails.py`, `medallion.py`, `scripts/secret_scan.py` | Functional overlap: input validation before work (guardrails ≈ input guardrail middleware), staged artifacts (bronze/silver/gold ≈ durable state), secret scanning ≈ PII/secret middleware. Different mechanisms, same intent. |
| LangSmith evals | `scripts/eval_retrieval.py` + `evals/*.jsonl` | Retrieval evals done (hit@1 / hit@k / MRR against seeded questions, CI-tested without a model); answer-quality / faithfulness scoring is the remaining gap. 300 unit tests, no LangSmith needed. |
| Prompt-injection defense for retrieved content | `format_context` delimited blocks | Shipped and documented: hits render inside a "treat as data" block for the consumer's user turn; enforcement stays with the consumer model. |

## 2. Where we deliberately differ (and why it's fine)

1. **No framework dependency.** The whole pipeline is httpx + PyMuPDF +
   sentence-transformers + LanceDB + Prefect. LangChain buys standard
   interfaces and an integration catalog; we buy zero version churn and a
   dependency tree small enough to audit (and it stays trivially importable
   from other projects — the original requirement).
2. **Typed dataclasses over metadata dicts.** `Record` fields are checked by
   the type system and LSP-clean; LangChain's `metadata: dict` is
   convention-only.
3. **One store per source slug** vs LangChain's "one index, filter by
   metadata". Ours is coarser but lets a consumer mount exactly the sources
   it wants with no filter syntax.
4. **Classification stage (LLM labels every chunk)** has no LangChain
   analogue — it's domain work (argument/quote/concept/figure/filler), the
   closest relative being a batch structured-output chain.
5. **Figure extraction with captions** is outside LangChain's loaders
   (community loaders dropped it); ours is a first-class stage with gold-layer
   persistence.

## 3. What LangChain would actually add for us

Honest list, ordered by value — with what the repo does today:

1. **Hybrid search / reranking at query time** — done without LangChain:
   `search_hybrid` is the default mode and `rerank_model` wires a
   cross-encoder (`store.build_reranker`). The `lancedb` integration's
   `query_type="hybrid"` + `LinearCombinationReranker` is the same idea.
2. **Structure-aware splitting for Markdown/HTML sources** — done:
   `chunk_document` splits on ATX headings and keeps a heading-path stack;
   `fetch_url` emits markdown so the headers survive extraction.
3. **Small-to-big retrieval** — done: `stages/chunk.small_to_big` regroups
   chunks into ~300-token children (the indexed granularity) under
   ~1500-token parents; children carry `parent_id`/`parent_text` and the
   context renderers prefer the parent text.
4. **A retrieval eval harness** — done: `scripts/eval_retrieval.py` over
   seeded questions in `evals/*.jsonl`, reported per store.

None of these justify adopting LangChain into the ingest path. Where LangChain
*does* make sense: **downstream consumer projects** that already use it and
just want a retriever over our LanceDB folders (`langchain-community` has a
LanceDB integration that reads the same store directory; our records are
plain rows, so mapping is trivial).

## 4. llama-server (Qwen4-35B-A3B-Q4_K_M) behind LangChain

If any project wants LangChain on top of this repo's stack, the mapping is:

```python
# Chat/completion: OpenAI-compatible surface of llama-server
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://127.0.0.1:9931/v1",   # llama-server
    api_key="unused",                       # server doesn't check
    model="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    model_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
    # ToolStrategy-style structured output (no native schema enforcement
    # on llama.cpp): with_structured_output(Schema, method="function_calling")
)
```

- **Structured output**: use `method="tool_calling"` (ToolStrategy). llama.cpp
  supports tool-call parsing for Qwen chat templates, but native
  JSON-schema enforcement (`method="json_schema"`) depends on server build —
  prefer tool-calling, as this repo's `chat_json` effectively emulates.
- **Embeddings**: two options — (a) keep our sentence-transformers `bge-m3`
  embedder (recommended: index is already built with it; LangChain's
  `HuggingFaceEmbeddings` produces identical vectors); or (b) if
  `llama-server` runs with `--embeddings`, `OpenAIEmbeddings(base_url=...,
  model=<embed model>)` works too — but only if the same model that built
  the index serves it.
- **Vector store**: `langchain-community`/`langchain-lancedb` pointing at
  `data/<slug>/gold/store.lance` reads our stores directly.
- **Do not** re-split or re-embed through LangChain; chunk boundaries and
  embedding model are baked into the gold layer.

## 5. Bottom line

Our implementation covers the same conceptual pipeline LangChain documents —
load → split → embed → index → retrieve — plus ingestion concerns LangChain
doesn't address (multi-source fetchers, medallion layout, LLM
classification, figure capture, resume, guardrails, secret scanning).
LangChain's value to us is as a **source of best practices** (chunk tuning
table, small-to-big, hybrid+rerank, retrieval evals, prompt-injection
hygiene) and as a **consumer-side adapter** for other projects, not as a
dependency to adopt here.