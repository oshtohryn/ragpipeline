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


def test_one_call_per_chunk():
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    client = FakeClient()
    out = classify_and_rank(chunks, [], client)
    assert len(client.prompts) == 3
    assert len(out) == 3
    assert {c.chunk_id for c in out} == {c.chunk_id for c in chunks}


def test_results_map_to_chunk_ids():
    chunks = [_chunk(0, text="alpha"), _chunk(1, text="beta")]
    client = FakeClient()
    out = classify_and_rank(chunks, [], client)
    by_id = {c.chunk_id: c for c in out}
    assert by_id["b-c00000"].summary == "sum"
    assert by_id["b-c00000"].kind == "concept"
    # chunk text is in the prompt
    assert "alpha" in client.prompts[0][1]
    assert "beta" in client.prompts[1][1]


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

    out = classify_and_rank(chunks, [], EchoClient(), workers=4)
    assert [c.chunk_id for c in out] == [c.chunk_id for c in chunks]
    assert [c.summary for c in out] == [ch.text for ch in chunks]
