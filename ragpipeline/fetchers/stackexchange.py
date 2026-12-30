"""Stack Exchange fetcher: questions + answers by site and tag.

Anonymous Stack Exchange API (~300 req/day quota, key raises to 10k/day).
Listing pages via /2.3/questions (sort=votes), then bodies via
/2.3/questions/{ids} with filter=withbody, <=20 ids per call.
"""
import json
import time
from datetime import UTC, datetime
from urllib.parse import urlencode

from ragpipeline.fetchers._common import _get_capped, _http_client, _now
from ragpipeline.fetchers.url import extract_html
from ragpipeline.models import Document
from ragpipeline.utils import slugify

API = "https://api.stackexchange.com"
_PAGE_SIZE = 100
_DETAIL_BATCH = 20
_ATTEMPTS = 3
_THROTTLE_BACKOFF = 65.0  # throttle_violation windows are minutes-scale


def se_slug(site: str, tagged: str) -> str:
    """Store slug for a (site, tag) pair, e.g. se-electronics-rf."""
    return f"se-{site.split('.')[0]}-{slugify(tagged)}"


def _se_get(client, url: str, params: dict, api_key: str = ""):
    """GET with `key` appended when set; retries 503/timeouts with
    2**(attempt+1) backoff; raises RuntimeError when attempts exhaust."""
    params = dict(params)
    if api_key:
        params["key"] = api_key
    full_url = f"{url}?{urlencode(params)}"
    last = None
    for attempt in range(_ATTEMPTS):
        try:
            resp = _get_capped(client, full_url)
            if resp.status_code == 200:
                data = resp.json()
                # throttle/quota errors arrive as HTTP 200 with an error
                # body — without this check the listing loop would see no
                # items and end quietly with zero questions
                err = data.get("error_name")
                if not err:
                    return data
                if err in ("throttle_violation", "read_quota",
                           "write_quota"):
                    last = f"API {err}"
                    if attempt < _ATTEMPTS - 1:
                        time.sleep(_THROTTLE_BACKOFF * (attempt + 1))
                        continue
                else:
                    raise RuntimeError(
                        f"stackexchange API error {err}: "
                        f"{data.get('error_message', '')} "
                        f"[{full_url}]")
            last = f"HTTP {resp.status_code}"
        except RuntimeError:
            raise
        except Exception as exc:  # timeouts / connection errors
            last = str(exc)
        if attempt < _ATTEMPTS - 1:
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"stackexchange {full_url} failed after {_ATTEMPTS} "
                       f"attempts: {last}")


def _iso_date(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).date().isoformat()


def fetch_stackexchange(site: str, tagged: str,
                        max_questions: int = 50,
                        min_score: int = 0,
                        min_answer_score: int = 0,
                        http=None, delay: float = 1.0,
                        bronze_root=None, api_key: str = "") -> list[Document]:
    """Fetch up to `max_questions` top-voted questions tagged `tagged` on
    `site` (e.g. electronics.stackexchange.com) plus their answers.

    One Document for the question body, one per answer body. Returns
    question-first, answers in API order.
    """
    client = _http_client(http=http)
    collected_at = _now()
    listing = f"{API}/2.3/questions"

    base = {"site": site, "tagged": tagged, "order": "desc",
            "sort": "votes", "pagesize": _PAGE_SIZE}

    # --- listing pages -------------------------------------------------
    questions: list[dict] = []
    page = 1
    while len(questions) < max_questions:
        params = dict(base, page=page)
        data = _se_get(client, listing, params, api_key)
        for item in data.get("items", []):
            if item.get("score", 0) >= min_score:
                questions.append(item)
        if not data.get("has_more") or not data.get("items"):
            break
        page += 1
        time.sleep(delay)
    questions = questions[:max_questions]

    if bronze_root is not None:
        from ragpipeline.medallion import bronze_path
        bronze_path(bronze_root, "se-listing",
                    f"{site}-tagged-{tagged}",
                    json.dumps(questions, ensure_ascii=False))

    # --- details with bodies (<=20 ids per call) ------------------------
    docs: list[Document] = []
    for start in range(0, len(questions), _DETAIL_BATCH):
        batch = questions[start:start + _DETAIL_BATCH]
        ids = ";".join(str(q["question_id"]) for q in batch)
        data = _se_get(client, f"{API}/2.3/questions/{ids}",
                       {"site": site, "filter": "withbody",
                        "order": "desc", "sort": "votes",
                        "pagesize": _DETAIL_BATCH}, api_key)
        for q in data.get("items", []):
            if bronze_root is not None:
                from ragpipeline.medallion import bronze_path
                bronze_path(bronze_root, "se-questions", str(q["question_id"]),
                            json.dumps(q, ensure_ascii=False))
            qid = str(q["question_id"])
            title = q.get("title", "")
            owner = (q.get("owner") or {}).get("display_name", "")
            posted = _iso_date(q.get("creation_date", 0))
            tags = list(q.get("tags") or [])
            _, body = extract_html(q.get("body", ""))
            docs.append(Document(
                doc_id=f"se-q-{qid}", source=se_slug(site, tagged),
                title=title, text=body, url=q.get("link", ""),
                collected_at=collected_at, author=owner, posted_at=posted,
                tags=tags, thread_id=qid, parent_id="", language="",
                chunk_hint="auto"))
            for ans in q.get("answers", []):
                if ans.get("score", 0) < min_answer_score:
                    continue
                aid = str(ans["answer_id"])
                a_owner = (ans.get("owner") or {}).get("display_name", "")
                _, a_body = extract_html(ans.get("body", ""))
                docs.append(Document(
                    doc_id=f"se-a-{aid}", source=se_slug(site, tagged),
                    title=title, text=a_body,
                    url=f"https://{site.split('.')[0]}.stackexchange.com/a/{aid}",
                    collected_at=collected_at, author=a_owner,
                    posted_at=_iso_date(ans.get("creation_date", 0)),
                    tags=tags, thread_id=qid, parent_id=qid, language="",
                    chunk_hint="auto"))
        time.sleep(delay)
    return docs
