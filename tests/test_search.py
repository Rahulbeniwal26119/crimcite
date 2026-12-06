import pytest
from qdrant_client import QdrantClient

from ingest.embed import sync_qdrant
from retrieve.search import search


@pytest.fixture
def client(chunks, cache):
    client = QdrantClient(":memory:")
    sync_qdrant(client, chunks, cache)
    return client


def test_best_match_comes_first(client, fake_embed):
    hits = search(client, "text 2", k=3, embed=fake_embed)
    assert len(hits) == 3
    assert hits[0].chunk.id == "2025_1_212_213:0002"
    assert hits[0].score == pytest.approx(1.0)


def test_hits_carry_what_is_needed_to_cite(client, fake_embed):
    hit = search(client, "text 2", k=1, embed=fake_embed)[0]
    assert hit.chunk.title == "A versus B"
    assert hit.chunk.citation == "[2025] 1 S.C.R. 212"
    assert (hit.chunk.page_start, hit.chunk.label_start) == (2, "213")
    assert hit.url == "https://example.com/a.pdf#page=2"


def test_empty_question_is_refused(client, fake_embed):
    with pytest.raises(ValueError, match="empty"):
        search(client, "   ", embed=fake_embed)
