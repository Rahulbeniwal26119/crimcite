import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from config import default_pipeline
from ingest.chunk import Chunk, chunk_settings, settings_path
from ingest.embed import DIM, text_hash


def make_chunk(number: int) -> dict:
    return asdict(
        Chunk(
            id=f"2025_1_212_213:{number:04d}",
            doc_id="2025_1_212_213",
            title="A versus B",
            section="judgment",
            page_start=number,
            page_end=number,
            label_start=str(211 + number),
            label_end=str(211 + number),
            source_url="https://example.com/a.pdf",
            citation="[2025] 1 S.C.R. 212",
            neutral_citation="2025 INSC 1",
            case_no="CRIMINAL APPEAL No. 1/2025",
            decision_date="2025-01-01",
            n_tokens=2,
            text=f"text {number}",
        )
    )


def write_corpus(path: Path, chunks: list[dict]) -> None:
    """A chunks file, with the settings file saying the default pipeline made it."""
    path.write_text("".join(json.dumps(chunk) + "\n" for chunk in chunks))
    settings_path(path).write_text(json.dumps(chunk_settings(default_pipeline())))


@pytest.fixture
def chunks():
    return [make_chunk(n) for n in (1, 2, 3)]


@pytest.fixture
def fake_embed():
    """A pretend model, so tests need no GPU: "text 2" points along axis 2."""

    def embed(texts):
        return np.eye(DIM, dtype=np.float32)[[int(text.split()[-1]) for text in texts]]

    return embed


@pytest.fixture
def cache(chunks, fake_embed):
    """Saved vectors for every test chunk, by text hash."""
    vectors = fake_embed([chunk["text"] for chunk in chunks])
    return {text_hash(chunk): vector for chunk, vector in zip(chunks, vectors, strict=True)}
