from ragpipeline.models import Chunk, Figure
from ragpipeline.stages.classify import PROMPT_TEMPLATE, classify_and_rank


def _chunk(no, text="chunk body text", p_start=1, p_end=1):
    return Chunk(chunk_id=f"b-c{no:05d}", book="b", text=text,
                 page_start=p_start, page_end=p_end, heading="")


class FakeClient:
    """Records prompts; returns canned JSON per call."""

    def __init__(self, kind="concept", score=0.7):
        self.prompts = []
        self.kind = kind
        self.score = score

    def chat_json(self, system, user, max_tokens=300):
        self.prompts.append((system, user))
        return {"kind": self.kind, "score": self.score, "summary": "sum"}


def test_small_batch_is_one_call():
    # <= batch_size passages go out as a single call, not one per chunk
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    client = FakeBatchClient()
    out = classify_and_rank(chunks, [], client)
    assert client.calls == 1
    assert len(out) == 3
    assert {c.chunk_id for c in out} == {c.chunk_id for c in chunks}


def test_results_map_to_chunk_ids():
    chunks = [_chunk(0, text="alpha"), _chunk(1, text="beta")]
    client = FakeClient()
    out = classify_and_rank(chunks, [], client)
    by_id = {c.chunk_id: c for c in out}
    assert by_id["b-c00000"].summary == "sum"
    assert by_id["b-c00000"].kind == "concept"
    # both passages travel in the same batched prompt
    assert "alpha" in client.prompts[0][1]
    assert "beta" in client.prompts[0][1]


def test_figure_caption_attached_for_same_pages():
    chunks = [_chunk(0, p_start=2, p_end=3)]
    fig = Figure(figure_id="b-fig0002-1", image_path="x.png",
                 caption="Skin depth area of a conductor.",
                 context="ctx", page_no=2)
    client = FakeClient()
    classify_and_rank(chunks, [fig], client)
    assert "Skin depth area of a conductor." in client.prompts[0][1]


def test_figure_caption_not_attached_for_other_pages():
    chunks = [_chunk(0, p_start=5, p_end=6)]
    fig = Figure(figure_id="b-fig0002-1", image_path="x.png",
                 caption="Unique caption xyz.", context="ctx", page_no=2)
    client = FakeClient()
    classify_and_rank(chunks, [fig], client)
    assert "Unique caption xyz." not in client.prompts[0][1]


def test_long_chunk_truncated():
    chunks = [_chunk(0, text="A" * 5000)]
    client = FakeClient()
    classify_and_rank(chunks, [], client)
    assert "A" * 1600 not in client.prompts[0][1]  # truncated to ~1500 chars


def test_prompt_template_mentions_kinds():
    for kind in ("argument", "quote", "concept", "figure", "filler"):
        assert kind in PROMPT_TEMPLATE

def test_prompt_covers_mixed_content_types():
    client = FakeClient()
    classify_and_rank([_chunk(0)], [], client)
    prompt = client.prompts[0][1]
    assert "Q&A" in prompt
    assert "video transcript" in prompt


def test_parallel_workers_preserve_chunk_order():
    # ThreadPoolExecutor.map keeps input order; the flow relies on
    # classifications aligning 1:1 with chunks
    chunks = [_chunk(i, text=f"chunk {i} body text") for i in range(8)]

    class EchoClient:
        def chat_json(self, system, user, max_tokens=300):
            passage = user.split("Passage:\n", 1)[1]
            return {"kind": "concept", "score": 0.5,
                    "summary": passage.splitlines()[0]}

    out = classify_and_rank(chunks, [], EchoClient(), workers=4,
                            batch_size=1)
    assert [c.chunk_id for c in out] == [c.chunk_id for c in chunks]
    assert [c.summary for c in out] == [ch.text for ch in chunks]


class FakeBatchClient:
    """Answers batch prompts with one JSON object per numbered passage."""

    def __init__(self, break_batches=frozenset()):
        self.calls = 0
        self.max_tokens_seen = []
        self.break_batches = break_batches  # batch indices returning junk

    def chat_json(self, system, user, max_tokens=300):
        idx = self.calls
        self.calls += 1
        self.max_tokens_seen.append((user.count("Passage "), max_tokens))
        n = user.count("Passage ")
        if idx in self.break_batches:
            return {"kind": "concept"}  # not a list -> fallback path
        return [{"n": i + 1, "kind": "concept", "score": 0.7,
                 "summary": "sum"} for i in range(n)]


def test_batching_reduces_call_count():
    chunks = [_chunk(i) for i in range(20)]
    client = FakeBatchClient()
    out = classify_and_rank(chunks, [], client, batch_size=8)
    assert client.calls == 3  # 8 + 8 + 4 passages per call
    assert len(out) == 20
    assert [c.chunk_id for c in out] == [c.chunk_id for c in chunks]


def test_small_input_is_one_call():
    chunks = [_chunk(i) for i in range(3)]
    client = FakeBatchClient()
    out = classify_and_rank(chunks, [], client, batch_size=8)
    assert client.calls == 1
    assert len(out) == 3


def test_malformed_batch_falls_back_to_single_calls():
    chunks = [_chunk(i) for i in range(10)]
    client = FakeBatchClient(break_batches={0})
    out = classify_and_rank(chunks, [], client, batch_size=8)
    assert len(out) == 10
    # broken batch (8 chunks) re-asked one by one: 1 + 8, plus the
    # healthy second batch's single call
    assert client.calls == 10


def test_batched_results_keep_chunk_order_with_workers():
    chunks = [_chunk(i, text=f"passage {i}") for i in range(16)]
    client = FakeBatchClient()
    out = classify_and_rank(chunks, [], client, batch_size=4, workers=2)
    assert [c.chunk_id for c in out] == [c.chunk_id for c in chunks]
    assert all(c.summary == "sum" for c in out)


def test_single_chunk_uses_single_template_prompt():
    chunks = [_chunk(0, text="alpha")]
    seen = []

    class DictClient:
        def chat_json(self, system, user, max_tokens=300):
            seen.append(user)
            return {"kind": "concept", "score": 0.7, "summary": "sum"}

    out = classify_and_rank(chunks, [], DictClient(), batch_size=8)
    assert len(out) == 1
    # one passage -> the original single-passage template, no numbering
    assert "Passage 1:" not in seen[0]


def test_batch_call_asks_for_headroom_max_tokens():
    """An 8-passage JSON array needs more than the 300-token default or
    the server truncates it mid-reply and every batch falls back."""
    chunks = [_chunk(i) for i in range(8)]
    client = FakeBatchClient()
    classify_and_rank(chunks, [], client, workers=1, batch_size=8)
    batch_calls = [(n, mt) for n, mt in client.max_tokens_seen if n > 1]
    assert batch_calls, "expected at least one batched call"
    for n, mt in batch_calls:
        assert mt >= 96 * n + 128
