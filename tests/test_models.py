"""Rich metadata fields on Document/Record + VideoMeta dataclass."""
from ragpipeline.models import Document, Record, VideoMeta


def test_document_new_fields_defaults():
    doc = Document(doc_id="d", source="s", title="t", text="x")
    assert doc.author == ""
    assert doc.posted_at == ""
    assert doc.tags == []
    assert doc.thread_id == ""
    assert doc.parent_id == ""
    assert doc.language == ""
    assert doc.chunk_hint == "auto"


def test_record_new_fields_defaults():
    rec = Record(chunk_id="c", book="b", text="x", kind="concept",
                 score=0.5, summary="s", page_start=1, page_end=1,
                 heading="", figure_id=None)
    assert rec.title == ""
    assert rec.author == ""
    assert rec.posted_at == ""
    assert rec.tags == []
    assert rec.thread_id == ""
    assert rec.parent_id == ""
    assert rec.language == ""


def test_record_tags_not_shared_between_instances():
    a = Record(chunk_id="a", book="b", text="x", kind="concept",
               score=0.5, summary="s", page_start=1, page_end=1,
               heading="", figure_id=None)
    b = Record(chunk_id="b", book="b", text="y", kind="concept",
               score=0.5, summary="s", page_start=1, page_end=1,
               heading="", figure_id=None)
    a.tags.append("rf")
    assert b.tags == []


def test_video_meta_defaults():
    meta = VideoMeta(video_id="abc", title="T", url="u")
    assert meta.author == ""
    assert meta.posted_at == ""
    assert meta.description == ""
