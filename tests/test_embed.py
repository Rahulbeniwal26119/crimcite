import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient

from ingest import embed
from ingest.embed import (
    COLLECTION,
    DIM,
    check_vectors,
    embed_missing,
    missing_texts,
    point_id,
    prune,
    read_cache,
    sync_qdrant,
    text_hash,
    write_cache,
)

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


def test_cache_from_another_model_revision_is_refused(tmp_path, cache, monkeypatch):
    monkeypatch.setattr(embed, "MODEL_REVISION", "an-older-revision")
    write_cache(tmp_path / "v.parquet", cache)
    monkeypatch.undo()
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


def test_prune_keeps_only_vectors_the_chunks_use(chunks, cache):
    assert prune(cache, chunks[:2]).keys() == {text_hash(chunk) for chunk in chunks[:2]}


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
    point = client.retrieve(COLLECTION, [point_id(chunks[0]["id"])])[0]
    assert point.payload["title"] == "A versus B (corrected)"


def test_chunks_that_no_longer_exist_are_deleted(client, chunks, cache):
    sync_qdrant(client, chunks, cache)
    assert sync_qdrant(client, chunks[:2], cache) == (0, 1)
    assert client.count(COLLECTION).count == 2


def test_rebuild_starts_from_an_empty_collection(client, chunks, cache):
    sync_qdrant(client, chunks, cache)
    assert sync_qdrant(client, chunks, cache, rebuild=True) == (3, 0)
