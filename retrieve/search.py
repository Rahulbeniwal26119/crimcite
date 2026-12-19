"""Dense top-k search: the passages closest in meaning to a question.

Usage (from the repo root, with Qdrant running and ingest.embed done):
    uv run python -m retrieve.search "Is a confession made to the police admissible?"
    uv run python -m retrieve.search "..." -k 10 --full
"""

import argparse
import sys
from dataclasses import dataclass

from qdrant_client import QdrantClient

from ingest.chunk import Chunk
from ingest.embed import CHUNK_HASH, DEFAULT, VECTOR_NAME, EmbedFn, connect, embed_texts


@dataclass(frozen=True)
class Hit:
    score: float  # cosine similarity: only meaningful compared with the other hits
    chunk: Chunk

    @property
    def url(self) -> str:
        """Opens the PDF at the passage's first page."""
        return f"{self.chunk.source_url}#page={self.chunk.page_start}"


def search(
    client: QdrantClient,
    question: str,
    k: int = 5,
    embed: EmbedFn = embed_texts,
    collection: str = DEFAULT.collection,
) -> list[Hit]:
    """The k passages closest to the question, best first.

    The question must be embedded by the same model as the passages in the collection, so
    this uses ingest.embed's function rather than its own. Another pipeline passes both.
    """
    if not question.strip():
        raise ValueError("the question is empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    vector = embed([question])[0]
    response = client.query_points(
        collection, query=vector.tolist(), using=VECTOR_NAME, limit=k, with_payload=True
    )
    return [Hit(score=point.score, chunk=to_chunk(point.payload)) for point in response.points]


def to_chunk(payload: dict) -> Chunk:
    """The stored chunk, without the fingerprint ingest.embed uses to sync Qdrant."""
    return Chunk(**{key: value for key, value in payload.items() if key != CHUNK_HASH})


# ------------------------------------------------------------------ cli


def show(rank: int, hit: Hit, full: bool) -> None:
    c = hit.chunk
    print(f"{rank}. {hit.score:.3f}  {c.title}")
    print(f"   {c.citation} | {c.decision_date} | {c.section}", end="")
    print(f" | pages {c.page_start}-{c.page_end} (printed {c.label_start}-{c.label_end})")
    print(f"   {hit.url}")
    text = c.text if full else " ".join(c.text.split())[:300] + " ..."
    print(f"   {text}\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Show the passages closest to a question.")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5, help="how many passages (default 5)")
    p.add_argument("--full", action="store_true", help="print whole passages")
    args = p.parse_args(argv)

    hits = search(connect(), args.question, args.k)
    for rank, hit in enumerate(hits, 1):
        show(rank, hit, args.full)
    return 0


if __name__ == "__main__":
    sys.exit(main())
