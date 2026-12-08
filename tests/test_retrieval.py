from __future__ import annotations

from tutor_router.config import DEFAULT_DOCS_DIR
from tutor_router.retrieval import BM25Index, normalize, tokens


def test_index_finds_relevant_passage() -> None:
    index = BM25Index.from_dir(DEFAULT_DOCS_DIR)
    assert len(index.passages) >= 50
    hits = index.search("Who stormed the Bastille?", k=3)
    assert hits[0].passage.doc == "french-revolution"
    assert hits[0].score > 2


def test_unrelated_query_scores_low() -> None:
    index = BM25Index.from_dir(DEFAULT_DOCS_DIR)
    hits = index.search("zzz qqq xylophone", k=3)
    assert hits == []


def test_tokens_and_normalize() -> None:
    assert tokens("The Cells are dividing") == ["cell", "dividin"]
    assert tokens("mitochondrion") == tokens("mitochondria")
    assert normalize("It\u2019s  the   Sun, really!") == "it's the sun really"
