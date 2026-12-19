"""Embed new chunks with BGE-M3, keep the vectors on disk, and load them into Qdrant.

Only text that has never been embedded goes to the GPU; everything else comes from the
vectors file. Run it after every ingest.chunk.

There is one vectors file per model and revision, shared by every config that uses that
model, and keyed by the text's hash: a text that any config's chunks ever held is never
embedded again. The file only grows; delete it to start over.

Usage (from the repo root, with Qdrant running: docker compose up -d):
    uv run python -m ingest.embed
    uv run python -m ingest.embed --config evals/configs/other.yaml

The model and the Qdrant collection come from the pipeline config (default:
config.DEFAULT_PIPELINE), which must be the one ingest.chunk made the chunks with.
"""

import argparse
import json
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from qdrant_client import QdrantClient, models

import config
from config import DEFAULT_PIPELINE, EmbedderConfig, PipelineConfig

if TYPE_CHECKING:  # importing these takes ~6 s, so load_model() imports them when needed
    from sentence_transformers import SentenceTransformer
from ingest.chunk import CHUNKS_DIR, check_chunks_match, chunks_path
from ingest.fetch import sha256_hex, write_atomic

# What cli.py serves, and what every function here uses unless given another config.
DEFAULT = config.default_pipeline()
DIM = 1024  # BGE-M3's; another model fails check_vectors until this follows the config

EMBEDDINGS_DIR = CHUNKS_DIR.parent / "embeddings"
LEGACY_VECTORS = "bge-m3.parquet"  # the one vectors file, before there was one per model
SAVE_EVERY = 2000  # texts; a crash loses at most this much GPU work (about 2 minutes)

VECTOR_NAME = "dense"  # named, so a sparse vector can join it later for hybrid search
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "crimcite.chunks")
CHUNK_HASH = "chunk_sha256"  # payload field: fingerprint of everything stored for a chunk

EmbedFn = Callable[[list[str]], np.ndarray]  # texts -> array of shape (len(texts), DIM)
Cache = dict[str, np.ndarray]  # text hash -> vector


# ------------------------------------------------------------------ the model


def pick_device(setting: str) -> str:
    """The torch device for an EMBED_DEVICE setting: auto, cuda or cpu."""
    import torch  # slow (~3 s), so only when the model is needed

    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("EMBED_DEVICE is cuda, but PyTorch sees no GPU")
    return setting


@cache
def load_model(embedder: EmbedderConfig = DEFAULT.embedder) -> "SentenceTransformer":
    """The model, loaded once. The first call takes seconds: torch itself is imported here.

    The chunker counted tokens with this model's tokenizer, so it must be the same model.
    """
    from sentence_transformers import SentenceTransformer

    device = pick_device(config.EMBED_DEVICE)
    model = SentenceTransformer(embedder.model, revision=embedder.revision, device=device)
    if device == "cuda":
        model.half()  # half the memory, practically the same vectors
    return model


def embed_texts(texts: list[str], embedder: EmbedderConfig = DEFAULT.embedder) -> np.ndarray:
    """One vector of length 1 per text, as float32."""
    vectors = load_model(embedder).encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > config.EMBED_BATCH_SIZE,
    )
    return np.asarray(vectors, dtype=np.float32)


def check_vectors(vectors: np.ndarray, n: int) -> np.ndarray:
    """Fail loudly on anything odd: a wrong shape, or vectors not of length 1."""
    if vectors.shape != (n, DIM):
        raise ValueError(f"expected shape {(n, DIM)}, got {vectors.shape}")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-2):
        raise ValueError("vectors are not normalised to length 1")
    return vectors


# ------------------------------------------------------------------ vectors on disk


def load_chunks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def text_hash(chunk: dict) -> str:
    """The cache key. Not the chunk id: ids are positions (doc:0001), so re-chunking can
    move the same text to another id, or put new text behind an old one."""
    return sha256_hex(chunk["text"].encode())


def vectors_path(embedder: EmbedderConfig) -> Path:
    """The vectors file for one model at one revision: BAAI--bge-m3@5617a9f61b02.parquet."""
    name = embedder.model.replace("/", "--")
    return EMBEDDINGS_DIR / f"{name}@{embedder.revision[:12]}.parquet"


def made_by(path: Path) -> tuple[str, str]:
    """(model, revision) that a vectors file says made its vectors."""
    meta = pq.read_schema(path).metadata or {}
    return meta.get(b"model", b"").decode(), meta.get(b"revision", b"").decode()


def adopt_legacy_cache(embedder: EmbedderConfig) -> None:
    """Give the single vectors file of before its model's name, if that model made it, so
    an upgrade embeds nothing again."""
    legacy, path = EMBEDDINGS_DIR / LEGACY_VECTORS, vectors_path(embedder)
    model = (embedder.model, embedder.revision)
    if legacy.exists() and not path.exists() and made_by(legacy) == model:
        legacy.rename(path)


def read_cache(path: Path, embedder: EmbedderConfig = DEFAULT.embedder) -> Cache:
    """Vectors saved by earlier runs, by text hash. Empty if there is no file yet."""
    if not path.exists():
        return {}
    if made_by(path) != (embedder.model, embedder.revision):
        raise ValueError(
            f"{path} was made with {made_by(path)}, "
            f"not ({embedder.model}, {embedder.revision}): vectors of two models can't be mixed"
        )
    table = pq.read_table(path, columns=["text_sha256", "vector"])
    vectors = table["vector"].combine_chunks().flatten().to_numpy().reshape(-1, DIM)
    return dict(zip(table["text_sha256"].to_pylist(), vectors, strict=True))


def write_cache(path: Path, cache: Cache, embedder: EmbedderConfig = DEFAULT.embedder) -> None:
    """Save every vector with its text hash, plus which model made them."""
    hashes = list(cache)
    vectors = np.stack([cache[h] for h in hashes]) if hashes else np.empty((0, DIM), np.float32)
    table = pa.table(
        {
            "text_sha256": hashes,
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1)), DIM),
        }
    ).replace_schema_metadata({"model": embedder.model, "revision": embedder.revision})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    write_atomic(path, sink.getvalue().to_pybytes())


def missing_texts(chunks: list[dict], cache: Cache) -> dict[str, str]:
    """Texts never embedded before, by hash. Identical texts are embedded once."""
    missing: dict[str, str] = {}
    for chunk in chunks:
        key = text_hash(chunk)
        if key not in cache:
            missing.setdefault(key, chunk["text"])
    return missing


def embed_missing(
    missing: dict[str, str],
    cache: Cache,
    path: Path,
    embed: EmbedFn = embed_texts,
    every: int = SAVE_EVERY,
    embedder: EmbedderConfig = DEFAULT.embedder,
) -> None:
    """Add vectors for the missing texts to the cache, saving the file after each slice.

    After a crash, the next run finds the saved vectors and carries on from there.
    """
    done = 0
    for piece in batched(missing.items(), every, strict=False):  # the last slice may be short
        keys, texts = zip(*piece, strict=True)
        vectors = check_vectors(embed(list(texts)), len(texts))
        cache.update(zip(keys, vectors, strict=True))
        write_cache(path, cache, embedder)
        done += len(texts)
        print(f"  {done}/{len(missing)} embedded and saved", flush=True)


# ------------------------------------------------------------------ qdrant


def connect() -> QdrantClient:
    """A client for the Qdrant that config points at (QDRANT_URL, QDRANT_API_KEY)."""
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be integers or UUIDs. The same chunk id always gives the same UUID."""
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def chunk_hash(chunk: dict) -> str:
    """Fingerprint of the whole chunk, so a corrected title is noticed, not only new text."""
    return sha256_hex(json.dumps(chunk, sort_keys=True, ensure_ascii=False).encode())


def stored_hashes(client: QdrantClient, collection: str) -> dict[str, str]:
    """Chunk id -> fingerprint of every point in Qdrant, reading only those two fields."""
    stored: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection,
            limit=1000,
            offset=offset,
            with_payload=["id", CHUNK_HASH],
            with_vectors=False,
        )
        for point in points:
            stored[point.payload["id"]] = point.payload.get(CHUNK_HASH, "")
        if offset is None:
            return stored


def sync_qdrant(
    client: QdrantClient,
    chunks: list[dict],
    cache: Cache,
    rebuild: bool = False,
    collection: str = DEFAULT.collection,
) -> tuple[int, int]:
    """Make the collection match the chunks; returns (upserted, deleted).

    New or changed chunks are upserted, chunks that no longer exist are deleted, and the
    rest is left alone, so search keeps working throughout.
    """
    if rebuild and client.collection_exists(collection):
        client.delete_collection(collection)
    if not client.collection_exists(collection):
        client.create_collection(
            collection,
            vectors_config={
                VECTOR_NAME: models.VectorParams(size=DIM, distance=models.Distance.COSINE)
            },
        )

    stored = stored_hashes(client, collection)
    fingerprints = {chunk["id"]: chunk_hash(chunk) for chunk in chunks}
    changed = [chunk for chunk in chunks if stored.get(chunk["id"]) != fingerprints[chunk["id"]]]
    removed = [chunk_id for chunk_id in stored if chunk_id not in fingerprints]

    if changed:
        points = (
            models.PointStruct(
                id=point_id(chunk["id"]),
                vector={VECTOR_NAME: cache[text_hash(chunk)].tolist()},
                # everything needed to show and cite the passage, plus its fingerprint
                payload={**chunk, CHUNK_HASH: fingerprints[chunk["id"]]},
            )
            for chunk in changed
        )
        client.upload_points(collection, points, batch_size=256, wait=True)
    if removed:
        ids = [point_id(chunk_id) for chunk_id in removed]
        client.delete(collection, points_selector=models.PointIdsList(points=ids), wait=True)

    count = client.count(collection, exact=True).count
    if count != len(chunks):
        raise ValueError(f"Qdrant has {count} points, expected {len(chunks)}")
    return len(changed), len(removed)


# ------------------------------------------------------------------ the whole step


@dataclass(frozen=True)
class IndexReport:
    chunks: int
    texts: int  # distinct chunk texts: identical texts share one vector
    cached: int  # of those, already in the vectors file
    embedded: int  # of those, embedded now
    upserted: int  # Qdrant points written: new or changed chunks
    deleted: int  # Qdrant points removed: chunks that no longer exist


def index(
    pipeline: PipelineConfig,
    client: QdrantClient,
    chunks_file: Path | None = None,
    vectors_file: Path | None = None,
    embed: EmbedFn | None = None,
    rebuild: bool = False,
    log: Callable[[str], None] = print,
) -> IndexReport:
    """Embed what the vectors file lacks, then make the config's collection match its chunks."""
    chunks_file = chunks_file or chunks_path(pipeline)
    check_chunks_match(pipeline, chunks_file)
    embedder = pipeline.embedder
    if vectors_file is None:
        adopt_legacy_cache(embedder)
        vectors_file = vectors_path(embedder)
    if embed is None:

        def embed(texts: list[str]) -> np.ndarray:
            return embed_texts(texts, embedder)

    chunks = load_chunks(chunks_file)
    cache = read_cache(vectors_file, embedder)
    missing = missing_texts(chunks, cache)
    texts = len({text_hash(chunk) for chunk in chunks})
    if missing:
        log(f"{len(missing)} of {texts} texts to embed, {len(cache)} vectors already saved")
        start = time.perf_counter()
        embed_missing(missing, cache, vectors_file, embed=embed, embedder=embedder)
        log(f"embedded in {time.perf_counter() - start:.0f} s")
    else:
        log(f"nothing new to embed: all {texts} texts have saved vectors")

    upserted, deleted = sync_qdrant(
        client, chunks, cache, rebuild=rebuild, collection=pipeline.collection
    )
    counts = f"{upserted} upserted, {deleted} deleted, {len(chunks)} points"
    log(f"Qdrant {pipeline.collection!r}: {counts}")
    return IndexReport(
        chunks=len(chunks),
        texts=texts,
        cached=texts - len(missing),
        embedded=len(missing),
        upserted=upserted,
        deleted=deleted,
    )


# ------------------------------------------------------------------ cli


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Embed new chunks and sync Qdrant with them.")
    p.add_argument("--config", type=Path, default=DEFAULT_PIPELINE, help="pipeline YAML")
    p.add_argument("--chunks", type=Path, help="default: data/chunks/COLLECTION.jsonl")
    p.add_argument("--vectors", type=Path, help="default: data/embeddings/MODEL@REVISION.parquet")
    p.add_argument(
        "--rebuild", action="store_true", help="recreate the collection, e.g. after changing it"
    )
    args = p.parse_args(argv)
    pipeline = PipelineConfig.from_yaml(args.config)
    index(pipeline, connect(), args.chunks, args.vectors, rebuild=args.rebuild)
    return 0


if __name__ == "__main__":
    sys.exit(main())
