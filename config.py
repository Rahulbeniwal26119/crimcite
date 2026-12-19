"""Settings, of two kinds.

Per machine, read from environment variables: where Qdrant is, how to use the GPU. Put
your values in .env (not committed; copy .env.example) and load it with
    uv run --env-file .env python -m ...
or run `export UV_ENV_FILE=.env` once per shell. Unset variables use the defaults below.

Per experiment, read from a YAML file in evals/configs/: how judgments are chunked, which
model embeds them, how many passages come back. A PipelineConfig names everything that
changes the results, so a saved run can be reproduced from its file. cli.py serves the
pipeline in DEFAULT_PIPELINE; ingest and evals take another with --config.
"""

import os
from functools import cache
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# ------------------------------------------------------------------ per machine


def _text(name: str, default: str | None) -> str | None:
    return os.environ.get(name) or default


def _whole_number(name: str, default: int) -> int:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None
    if number < 1:
        raise ValueError(f"{name} must be at least 1, got {number}")
    return number


def _choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = (os.environ.get(name) or default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, got {value!r}")
    return value


QDRANT_URL = _text("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = _text("QDRANT_API_KEY", None)  # needed once Qdrant is not on localhost
EMBED_BATCH_SIZE = _whole_number("EMBED_BATCH_SIZE", 16)  # 16 is fastest on a 4 GB RTX 3050
# auto: the GPU if PyTorch sees one. cpu starts faster for a one-off search, but embeds
# chunks many times slower, so set it per command rather than in .env.
EMBED_DEVICE = _choice("EMBED_DEVICE", "auto", ("auto", "cuda", "cpu"))


# ------------------------------------------------------------------ per experiment

CONFIGS_DIR = Path(__file__).resolve().parent / "evals" / "configs"
DEFAULT_PIPELINE = CONFIGS_DIR / "baseline.yaml"


class _Strict(BaseModel):
    # forbid: a misspelt key fails instead of silently keeping a default.
    # frozen: a config can't change halfway through a run, and can be a cache key.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkerConfig(_Strict):
    name: Literal["paragraph"]  # numbered paragraphs packed together: ingest/chunk.py
    size: int = Field(ge=1)  # most tokens in a chunk, overlap included
    overlap: int = Field(ge=0)  # tokens repeated from the end of the chunk before

    @model_validator(mode="after")
    def _overlap_leaves_room(self) -> Self:
        if self.overlap >= self.size:
            raise ValueError(f"overlap ({self.overlap}) must be less than size ({self.size})")
        return self


class EmbedderConfig(_Strict):
    model: str = Field(min_length=1)  # a Hugging Face model; its tokenizer counts chunk tokens
    # A commit, not a branch: the same name can serve different weights later.
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")


class RetrievalConfig(_Strict):
    search: Literal["dense"]
    top_k: int = Field(ge=1)  # passages retrieved and scored by recall
    answer_k: int = Field(ge=1)  # the first answer_k of them go to the answer model

    @model_validator(mode="after")
    def _answer_from_retrieved(self) -> Self:
        if self.answer_k > self.top_k:
            raise ValueError(f"answer_k ({self.answer_k}) must not exceed top_k ({self.top_k})")
        return self


class PipelineConfig(_Strict):
    name: str = Field(min_length=1)
    # The Qdrant collection holding this pipeline's chunks, and the name of their chunks
    # file. Configs that chunk and embed alike can share one; others must not.
    collection: str = Field(pattern=r"^[a-z0-9_]+$")
    chunker: ChunkerConfig
    embedder: EmbedderConfig
    retrieval: RetrievalConfig

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        """Read and check one config file; every error names the file."""
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            return cls.model_validate(data)
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise ValueError(f"{path}: {error}") from None


@cache
def default_pipeline() -> PipelineConfig:
    """The pipeline cli.py serves. Read once."""
    return PipelineConfig.from_yaml(DEFAULT_PIPELINE)
