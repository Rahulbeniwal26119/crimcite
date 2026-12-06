"""Settings that differ between machines, read from environment variables.

Put your values in .env (not committed; copy .env.example) and load it with
    uv run --env-file .env python -m ...
or run `export UV_ENV_FILE=.env` once per shell. Unset variables use the defaults below.

Only settings that may differ between machines belong here. The embedding model is pinned
in ingest/embed.py: changing it invalidates every stored vector.
"""

import os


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
