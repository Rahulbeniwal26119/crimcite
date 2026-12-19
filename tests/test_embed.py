import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient

from ingest.embed import (
    DEFAULT,
    DIM,
    LEGACY_VECTORS,
    adopt_legacy_cache,
    check_vectors,
    embed_missing,
    index,
    missing_texts,
    point_id,
    read_cache,
    sync_qdrant,
    text_hash,
    vectors_path,
    write_cache,
)
from tests.conftest import make_chunk

# ------------------------------------------------------------------ checks


def test_wrong_shape_fails():
    with pytest.raises(ValueError, match="shape"):
        check_vectors(np.ones((2, 3), dtype=np.float32), 2)


def test_vectors_not_of_length_one_fail():
    with pytest.raises(ValueError, match="length 1"):
        check_vectors(np.ones((2, DIM), dtype=np.float32), 2)


# ------------------------------------------------------------------ the vectors file


def test_no_file_means_an_empty_cache(tmp_path):
    assert read_cache(tmp_path / "none.parquet") == {}


def test_cache_survives_the_round_trip(tmp_path, cache):
    write_cache(tmp_path / "v.parquet", cache)
    loaded = read_cache(tmp_path / "v.parquet")
    assert loaded.keys() == cache.keys()
    for key, vector in cache.items():
        np.testing.assert_array_equal(loaded[key], vector)


def test_cache_from_another_model_revision_is_refused(tmp_path, cache):
    older = DEFAULT.embedder.model_copy(update={"revision": "0" * 40})
    write_cache(tmp_path / "v.parquet", cache, older)
    with pytest.raises(ValueError, match="was made with"):
        read_cache(tmp_path / "v.parquet")


def test_only_new_texts_are_embedded(tmp_path, chunks, cache, fake_embed):
    saved = {key: vector for key, vector in cache.items() if key != text_hash(chunks[2])}
    asked = []

    def model(texts):
        asked.extend(texts)
        return fake_embed(texts)

    embed_missing(missing_texts(chunks, saved), saved, tmp_path / "v.parquet", model)
    assert asked == ["text 3"]
    assert read_cache(tmp_path / "v.parquet").keys() == cache.keys()


def test_identical_texts_are_embedded_once(chunks):
    twin = {**chunks[0], "id": "2025_1_212_213:0004"}
    assert len(missing_texts([*chunks, twin], {})) == 3


def test_a_crash_keeps_the_slices_already_done(tmp_path, chunks, fake_embed):
    calls = 0

    def crashes_on_second_slice(texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("GPU fell over")
        return fake_embed(texts)

    missing = missing_texts(chunks, {})
    with pytest.raises(RuntimeError):
        embed_missing(missing, {}, tmp_path / "v.parquet", crashes_on_second_slice, every=2)
    assert len(read_cache(tmp_path / "v.parquet")) == 2


# ------------------------------------------------------------------ qdrant


def test_point_id_is_a_stable_uuid():
    first = point_id("2025_1_212_213:0001")
    assert first == point_id("2025_1_212_213:0001")
    assert first != point_id("2025_1_212_213:0002")
    assert str(uuid.UUID(first)) == first


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def test_first_sync_uploads_everything_and_the_next_nothing(client, chunks, cache):
    assert sync_qdrant(client, chunks, cache) == (3, 0)
    assert sync_qdrant(client, chunks, cache) == (0, 0)


def test_corrected_metadata_is_upserted(client, chunks, cache):
    sync_qdrant(client, chunks, cache)
    corrected = [{**chunks[0], "title": "A versus B (corrected)"}, *chunks[1:]]
    assert sync_qdrant(client, corrected, cache) == (1, 0)
    point = client.retrieve(DEFAULT.collection, [point_id(chunks[0]["id"])])[0]
    assert point.payload["title"] == "A versus B (corrected)"


def test_chunks_that_no_longer_exist_are_deleted(client, chunks, cache):
    sync_qdrant(client, chunks, cache)
    assert sync_qdrant(client, chunks[:2], cache) == (0, 1)
    assert client.count(DEFAULT.collection).count == 2


def test_rebuild_starts_from_an_empty_collection(client, chunks, cache):
    sync_qdrant(client, chunks, cache)
    assert sync_qdrant(client, chunks, cache, rebuild=True) == (3, 0)


# ------------------------------------------------------------------ one vectors file per model


def test_each_model_revision_has_its_own_vectors_file():
    other = DEFAULT.embedder.model_copy(update={"revision": "1" * 40})
    assert vectors_path(DEFAULT.embedder).name == "BAAI--bge-m3@5617a9f61b02.parquet"
    assert vectors_path(other) != vectors_path(DEFAULT.embedder)


def test_the_old_vectors_file_is_adopted_by_its_model(data_dir, cache):
    (data_dir / "embeddings").mkdir()
    write_cache(data_dir / "embeddings" / LEGACY_VECTORS, cache)
    adopt_legacy_cache(DEFAULT.embedder)
    assert read_cache(vectors_path(DEFAULT.embedder)).keys() == cache.keys()
    assert not (data_dir / "embeddings" / LEGACY_VECTORS).exists()


def test_the_old_vectors_file_is_left_alone_by_another_model(data_dir, cache):
    (data_dir / "embeddings").mkdir()
    write_cache(data_dir / "embeddings" / LEGACY_VECTORS, cache)
    other = DEFAULT.embedder.model_copy(update={"revision": "1" * 40})
    adopt_legacy_cache(other)
    assert (data_dir / "embeddings" / LEGACY_VECTORS).exists()
    assert not vectors_path(other).exists()


# ------------------------------------------------------------------ the whole step, across configs


def small(collection: str = "small"):
    """B0's embedder with other chunks: a config that shares B0's vectors file."""
    return DEFAULT.model_copy(
        update={
            "name": collection,
            "collection": collection,
            "chunker": DEFAULT.chunker.model_copy(update={"size": 400, "overlap": 50}),
        }
    )


def counting(fake_embed):
    asked = []

    def embed(texts):
        asked.extend(texts)
        return fake_embed(texts)

    return embed, asked


def test_text_one_config_embedded_is_never_embedded_again(corpus, fake_embed):
    client = QdrantClient(":memory:")
    corpus([make_chunk(n) for n in (1, 2, 3)])
    corpus([make_chunk(n) for n in (2, 3, 4)], small())
    embed, asked = counting(fake_embed)

    first = index(DEFAULT, client, embed=embed, log=lambda _: None)
    assert (first.cached, first.embedded) == (0, 3)
    other = index(small(), client, embed=embed, log=lambda _: None)
    assert (other.cached, other.embedded) == (2, 1)  # only "text 4" is new
    back = index(DEFAULT, client, embed=embed, log=lambda _: None)
    assert (back.cached, back.embedded) == (3, 0)  # switching back costs nothing
    assert asked == ["text 1", "text 2", "text 3", "text 4"]
    assert client.count(DEFAULT.collection).count == 3
    assert client.count("small").count == 3


def test_another_model_revision_reuses_nothing(corpus, fake_embed):
    client = QdrantClient(":memory:")
    other = DEFAULT.model_copy(
        update={
            "name": "other",
            "collection": "other",
            "embedder": DEFAULT.embedder.model_copy(update={"revision": "1" * 40}),
        }
    )
    corpus([make_chunk(n) for n in (1, 2)])
    corpus([make_chunk(n) for n in (1, 2)], other)
    embed, asked = counting(fake_embed)
    index(DEFAULT, client, embed=embed, log=lambda _: None)
    report = index(other, client, embed=embed, log=lambda _: None)
    assert (report.cached, report.embedded) == (0, 2)
    assert asked == ["text 1", "text 2", "text 1", "text 2"]


def test_chunks_made_another_way_are_not_indexed(corpus, fake_embed):
    path = corpus([make_chunk(1)], small())
    with pytest.raises(ValueError, match="not with config"):
        index(DEFAULT, QdrantClient(":memory:"), chunks_file=path, embed=fake_embed)
