"""Stack Exchange fetcher — FakeHTTP only, no network."""
import json

import pytest
from datetime import datetime, timezone

from ragpipeline.fetchers.stackexchange import (
    fetch_stackexchange, se_slug,
)
from tests.fetchers_helpers import FakeHTTP, FakeResponse

EPOCH = 1709251200  # 2024-03-01T00:00:00Z
EPOCH_ISO = datetime.fromtimestamp(EPOCH, tz=timezone.utc).date().isoformat()

LIST_URL = "https://api.stackexchange.com/2.3/questions?"
DETAIL_URL = "https://api.stackexchange.com/2.3/questions/"

_Q42 = {
    "question_id": 42,
    "title": "Why does skin effect matter at RF?",
    "score": 10,
    "tags": ["rf", "antenna"],
    "owner": {"display_name": "alice"},
    "creation_date": EPOCH,
    "link": "https://electronics.stackexchange.com/q/42",
}
_Q43 = dict(_Q42, question_id=43, score=2,
            title="How to read a smith chart?",
            owner={"display_name": "carol"},
            link="https://electronics.stackexchange.com/q/43")

_DETAIL_42 = dict(_Q42,
                  body="<p>Skin effect forces current to the surface of a "
                       "conductor above a few megahertz.</p>",
                  answers=[
                      {"answer_id": 100, "question_id": 42, "score": 7,
                       "owner": {"display_name": "bob"},
                       "creation_date": EPOCH + 60,
                       "body": "<p>Because resistance rises with "
                               "frequency.</p>"},
                      {"answer_id": 101, "question_id": 42, "score": 0,
                       "owner": {"display_name": "dave"},
                       "creation_date": EPOCH + 120,
                       "body": "<p>Short low-vote answer.</p>"},
                  ])


def _listing(items, has_more=False):
    return FakeResponse(json_data={"items": items, "has_more": has_more,
                                   "page": 1})


def _detail(item):
    return FakeResponse(json_data={"items": [item], "has_more": False})


def test_se_slug():
    assert se_slug("electronics.stackexchange.com", "rf") == "se-electronics-rf"
    assert se_slug("ham.stackexchange.com", "Antenna Design") == \
        "se-ham-antenna-design"


def test_fetch_question_and_answers():
    routes = {
        LIST_URL: _listing([_Q42]),
        DETAIL_URL: _detail(_DETAIL_42),
    }
    docs = fetch_stackexchange("electronics.stackexchange.com", "rf",
                               http=FakeHTTP(routes), delay=0.0)
    by_id = {d.doc_id: d for d in docs}
    assert len(docs) == 3  # question + 2 answers
    q = by_id["se-q-42"]
    assert q.title == "Why does skin effect matter at RF?"
    assert "Skin effect forces current" in q.text
    assert q.author == "alice"
    assert q.posted_at == EPOCH_ISO
    assert q.tags == ["rf", "antenna"]
    assert q.thread_id == "42"
    assert q.parent_id == ""
    assert q.url == "https://electronics.stackexchange.com/q/42"
    a = by_id["se-a-100"]
    assert a.thread_id == "42"
    assert a.parent_id == "42"
    assert a.author == "bob"
    assert "/a/100" in a.url or "100" in a.url


def test_min_score_drops_low_question():
    routes = {
        LIST_URL: _listing([_Q42, _Q43]),
        DETAIL_URL: _detail(_DETAIL_42),
    }
    docs = fetch_stackexchange("electronics.stackexchange.com", "rf",
                               min_score=5, http=FakeHTTP(routes), delay=0.0)
    assert {d.doc_id for d in docs} == {"se-q-42", "se-a-100", "se-a-101"}


def test_min_answer_score_filters():
    routes = {
        LIST_URL: _listing([_Q42]),
        DETAIL_URL: _detail(_DETAIL_42),
    }
    docs = fetch_stackexchange("electronics.stackexchange.com", "rf",
                               min_answer_score=1,
                               http=FakeHTTP(routes), delay=0.0)
    assert {d.doc_id for d in docs} == {"se-q-42", "se-a-100"}


def test_bronze_dumps_written(tmp_path):
    routes = {
        LIST_URL: _listing([_Q42]),
        DETAIL_URL: _detail(_DETAIL_42),
    }
    fetch_stackexchange("electronics.stackexchange.com", "rf",
                        http=FakeHTTP(routes), delay=0.0,
                        bronze_root=tmp_path)
    files = list((tmp_path / "bronze" / "se-questions").glob("*.raw"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["question_id"] == 42


def test_retry_recovers_from_503():
    calls = {"n": 0}

    def flaky(url):
        calls["n"] += 1
        if calls["n"] <= 2:
            return FakeResponse(status_code=503, text="rate limited")
        return _listing([_Q42])

    routes = {LIST_URL: flaky, DETAIL_URL: _detail(_DETAIL_42)}
    docs = fetch_stackexchange("electronics.stackexchange.com", "rf",
                               http=FakeHTTP(routes), delay=0.0)
    assert len(docs) == 3


def test_permanent_503_raises():
    routes = {LIST_URL: FakeResponse(status_code=503, text="nope")}
    import pytest
    with pytest.raises(RuntimeError):
        fetch_stackexchange("electronics.stackexchange.com", "rf",
                            http=FakeHTTP(routes), delay=0.0)

def test_throttle_violation_retries(monkeypatch):
    # SE returns 200 + {"error_name": "throttle_violation"} when the
    # anonymous quota is exhausted — must back off and retry, not end
    # the listing with zero questions
    import ragpipeline.fetchers.stackexchange as se
    monkeypatch.setattr(se.time, "sleep", lambda s: None)
    calls = []

    def route(url):
        calls.append(url)
        if len(calls) == 1:
            return FakeResponse(200, json_data={
                "error_id": 502, "error_name": "throttle_violation",
                "error_message": "invalid key"})
        return _listing([_Q42])

    http = FakeHTTP(routes={"https": route})
    docs = fetch_stackexchange("electronics.stackexchange.com", "rf",
                               max_questions=5, http=http, delay=0)
    assert len(calls) >= 2
    assert docs[0].doc_id == "se-q-42"


def test_api_error_body_raises(monkeypatch):
    # a non-throttle API error must fail loudly, not silently end the
    # listing with whatever was already collected
    import ragpipeline.fetchers.stackexchange as se
    monkeypatch.setattr(se.time, "sleep", lambda s: None)

    def route(url):
        return FakeResponse(200, json_data={
            "error_id": 400, "error_name": "invalid_parameters",
            "error_message": "Invalid page number"})

    http = FakeHTTP(routes={"https": route})
    with pytest.raises(RuntimeError, match="invalid_parameters"):
        fetch_stackexchange("electronics.stackexchange.com", "rf",
                            max_questions=5, http=http, delay=0)
