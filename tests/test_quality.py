"""Quality filters: content hashing, language detection, doc filtering."""
from ragpipeline.models import Document
from ragpipeline.quality import (
    content_hash,
    detect_language,
    filter_documents,
    normalize_text,
)

EN_DOC = ("Skin effect is the tendency of alternating current to distribute "
          "itself within a conductor such that the current density is largest "
          "near the surface of the conductor and decreases with greater "
          "depths in the conductor.")

FR_DOC = ("L'effet de surface est la tendance du courant alternatif a se "
          "distribuer a l'interieur d'un conducteur de sorte que la densite "
          "de courant soit maximale pres de la surface du conducteur.")


def _doc(doc_id, text):
    return Document(doc_id=doc_id, source="s", title="t", text=text)


def test_normalize_text_case_and_whitespace():
    assert normalize_text("Hello   WORLD\n\tx") == normalize_text(
        "hello world x")


def test_content_hash_stable_and_distinct():
    assert content_hash("Hello   WORLD") == content_hash("hello world")
    assert content_hash("hello world") != content_hash("hello earth")


def test_detect_language():
    assert detect_language(EN_DOC) == "en"
    assert detect_language(FR_DOC) == "fr"


def test_filter_drops_too_short():
    docs = [_doc("ok", EN_DOC), _doc("tiny", "short post")]
    kept, drops = filter_documents(docs, min_chars=200, languages=None)
    assert [d.doc_id for d in kept] == ["ok"]
    assert drops == [("tiny", "too short")]


def test_filter_language_allowlist():
    docs = [_doc("en", EN_DOC), _doc("fr", FR_DOC)]
    kept, drops = filter_documents(docs, min_chars=10, languages=["en"])
    assert [d.doc_id for d in kept] == ["en"]
    assert len(drops) == 1
    assert drops[0][0] == "fr"
    assert drops[0][1].startswith("language:")


def test_filter_sets_language_on_kept_docs():
    kept, _ = filter_documents([_doc("en", EN_DOC)], min_chars=10,
                               languages=None)
    assert kept[0].language == "en"


def test_filter_languages_none_disables_check():
    docs = [_doc("en", EN_DOC), _doc("fr", FR_DOC)]
    kept, drops = filter_documents(docs, min_chars=10, languages=None)
    assert [d.doc_id for d in kept] == ["en", "fr"]
    assert drops == []
