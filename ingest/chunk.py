"""Split parsed judgments into chunks that can be cited.

Usage (from the repo root):
    uv run python -m ingest.chunk                       # write data/chunks/chunks_bge_m3.jsonl
    uv run python -m ingest.chunk --config evals/configs/other.yaml   # chunk another way
    uv run python -m ingest.chunk --show 2025_10_212_252 --number 3   # check one chunk by eye

Chunk size, overlap and the tokenizer that counts tokens come from the pipeline config
(default: config.DEFAULT_PIPELINE). The chunks file is named after the config's Qdrant
collection, so each index has its own. Next to it goes a small file saying which settings
made the chunks: ingest.embed and the evals refuse chunks made another way, and a config
can't overwrite chunks that another config, with other settings, made under that name.
"""

import argparse
import json
import re
import sys
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path

from tokenizers import Tokenizer

from config import DEFAULT_PIPELINE, ChunkerConfig, EmbedderConfig, PipelineConfig
from ingest.fetch import MANIFEST_PATH, load_manifest, write_atomic
from ingest.parse import RAW_DIR, Page, load_metadata, parse_document

CHUNKS_DIR = RAW_DIR.parent / "chunks"

JUDGMENT_RE = re.compile(r"(?m)^Judgment / Order of the Supreme Court$")
PARA_RE = re.compile(r"(?m)^(\d{1,3})\.(?=\s)")  # a line starting like "70. "

Span = tuple[int, int]  # (start, end); end is not included
OffsetsFn = Callable[[str], list[Span]]  # text -> character span of every token


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str  # "headnote" (written by editors) or "judgment" (the court's words)
    page_start: int
    page_end: int
    label_start: str  # printed S.C.R. page numbers
    label_end: str
    source_url: str
    citation: str
    neutral_citation: str
    case_no: str
    decision_date: str
    n_tokens: int
    text: str


# ------------------------------------------------------------------ tokens


@cache
def load_tokenizer(embedder: EmbedderConfig) -> Tokenizer:
    """The embedding model's own tokenizer, at its pinned revision, so chunk sizes are
    counted exactly as the model will count them."""
    return Tokenizer.from_pretrained(embedder.model, revision=embedder.revision)


def token_offsets(embedder: EmbedderConfig) -> OffsetsFn:
    """Character span of every token, without the special <s> and </s>."""

    def offsets_of(text: str) -> list[Span]:
        return load_tokenizer(embedder).encode(text, add_special_tokens=False).offsets

    return offsets_of


# ------------------------------------------------------------------ where to cut (characters)


def judgment_start(text: str) -> int:
    """Where the court's own words begin."""
    match = JUDGMENT_RE.search(text)
    if match is None:
        raise ValueError("no 'Judgment / Order of the Supreme Court' line")
    return match.start()


def paragraph_starts(text: str, begin: int = 0) -> list[int]:
    """Where each real numbered paragraph begins.

    Lists and quoted judgments have numbers too, so a number only counts if it is the next
    one expected. Numbering may start at 2, because the first paragraph is often unnumbered.
    """
    starts = []
    expected = None
    for match in PARA_RE.finditer(text, begin):
        number = int(match[1])
        is_real = number in (1, 2) if expected is None else number == expected
        if is_real:
            starts.append(match.start())
            expected = number + 1
    return starts


# ------------------------------------------------------------------ how to cut (tokens)


def to_token(char: int, offsets: list[Span]) -> int:
    """Index of the token that contains this character.

    Compare with token *ends*: a token often starts one character early, on the space or
    newline before its word.
    """
    return bisect_right(offsets, char, key=lambda span: span[1])


def split_long(start: int, end: int, new_tokens: int) -> list[Span]:
    """Cut one unit into pieces of at most new_tokens.

    new_tokens is the chunk size less the overlap: the room left once the overlap is added.
    """
    return [(s, min(s + new_tokens, end)) for s in range(start, end, new_tokens)]


def pack(pieces: list[Span], judgment: int, new_tokens: int) -> list[Span]:
    """Join neighbouring pieces up to new_tokens, never across the judgment line."""
    packed: list[Span] = []
    for start, end in pieces:
        fits = bool(packed) and end - packed[-1][0] <= new_tokens
        if fits and start != judgment:
            packed[-1] = (packed[-1][0], end)
        else:
            packed.append((start, end))
    return packed


def add_overlap(spans: list[Span], judgment: int, overlap: int) -> list[Span]:
    """Start each span overlap tokens earlier, staying inside its own section."""
    result = []
    for start, end in spans:
        section_start = judgment if start >= judgment else 0
        result.append((max(section_start, start - overlap), end))
    # A tiny span can end up entirely inside the next one's overlap: drop it.
    return [span for span, after in pairwise(result) if after[0] > span[0]] + result[-1:]


# ------------------------------------------------------------------ putting it together


def join_pages(pages: list[Page]) -> tuple[str, list[int]]:
    """One text for the whole document, and the character where each page starts."""
    starts = []
    position = 0
    for page in pages:
        starts.append(position)
        position += len(page.text) + 1  # +1 for the newline between pages
    return "\n".join(page.text for page in pages), starts


def chunk_document(
    pages: list[Page], meta: dict, chunker: ChunkerConfig, offsets_of: OffsetsFn
) -> list[Chunk]:
    text, page_starts = join_pages(pages)
    offsets = offsets_of(text)

    judgment_char = judgment_start(text)
    cuts = {0, judgment_char, *paragraph_starts(text, judgment_char)}
    tokens = sorted({to_token(char, offsets) for char in cuts} | {len(offsets)})
    judgment = to_token(judgment_char, offsets)

    new_tokens = chunker.size - chunker.overlap
    pieces = [
        piece for start, end in pairwise(tokens) for piece in split_long(start, end, new_tokens)
    ]
    spans = add_overlap(pack(pieces, judgment, new_tokens), judgment, chunker.overlap)

    chunks = []
    for number, (start, end) in enumerate(spans, 1):
        raw = text[offsets[start][0] : offsets[end - 1][1]]
        body = raw.strip()
        first_char = offsets[start][0] + len(raw) - len(raw.lstrip())
        last_char = first_char + len(body) - 1
        first = pages[bisect_right(page_starts, first_char) - 1]
        last = pages[bisect_right(page_starts, last_char) - 1]
        chunk = Chunk(
            id=f"{first.doc_id}:{number:04d}",
            doc_id=first.doc_id,
            title=first.title,
            section="judgment" if start >= judgment else "headnote",
            page_start=first.page,
            page_end=last.page,
            label_start=first.page_label,
            label_end=last.page_label,
            source_url=first.source_url,
            citation=meta["citation"],
            neutral_citation=meta["neutral_citation"],
            case_no=meta["case_no"],
            decision_date=meta["decision_date"],
            n_tokens=end - start,
            text=body,
        )
        check(chunk, chunker.size)
        chunks.append(chunk)
    return chunks


def check(chunk: Chunk, size: int) -> None:
    """Fail loudly: a chunk that cannot be cited must never reach the index."""
    missing = [name for name, value in asdict(chunk).items() if value == ""]
    if missing:
        raise ValueError(f"{chunk.id}: missing {', '.join(missing)}")
    if chunk.n_tokens > size:
        raise ValueError(f"{chunk.id}: {chunk.n_tokens} tokens, limit is {size}")


def chunk_by_id(doc_id: str, pipeline: PipelineConfig, raw_dir: Path = RAW_DIR) -> list[Chunk]:
    try:
        return chunk_document(
            parse_document(doc_id, raw_dir),
            load_metadata(doc_id, raw_dir),
            pipeline.chunker,
            token_offsets(pipeline.embedder),
        )
    except ValueError as exc:
        raise ValueError(f"{doc_id}: {exc}") from exc


# ------------------------------------------------------------------ files, and what made them


def chunks_path(pipeline: PipelineConfig) -> Path:
    """One chunks file per collection: the chunks that collection is filled from."""
    return CHUNKS_DIR / f"{pipeline.collection}.jsonl"


def settings_path(chunks_file: Path) -> Path:
    """chunks_bge_m3.jsonl -> chunks_bge_m3.settings.json, beside it."""
    return chunks_file.with_suffix(".settings.json")


def chunk_settings(pipeline: PipelineConfig) -> dict:
    """Everything that decides the chunks' text: the chunker and the tokenizer counting."""
    return {
        "chunker": pipeline.chunker.model_dump(),
        "tokenizer": pipeline.embedder.model_dump(),
    }


def check_chunks_match(pipeline: PipelineConfig, chunks_file: Path) -> None:
    """Fail unless these chunks were made with this pipeline's chunker and tokenizer."""
    path = settings_path(chunks_file)
    if not path.exists():
        raise ValueError(f"{path} is missing: rerun python -m ingest.chunk --config ...")
    made_with = json.loads(path.read_text(encoding="utf-8"))
    if made_with != chunk_settings(pipeline):
        raise ValueError(
            f"{chunks_file} was made with {made_with}, not with config {pipeline.name!r}: "
            "rerun python -m ingest.chunk with that config"
        )


def check_can_write(pipeline: PipelineConfig, chunks_file: Path) -> None:
    """Refuse to replace chunks that other settings made: that would swap another config's
    index out from under it. Chunks with no settings file predate the check."""
    path = settings_path(chunks_file)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != chunk_settings(pipeline):
        raise ValueError(
            f"{chunks_file} holds chunks made with other settings: give config "
            f"{pipeline.name!r} its own collection name"
        )


def write_chunks(pipeline: PipelineConfig, chunks_file: Path) -> list[Chunk]:
    """Chunk every document in the manifest and save them, with the settings that made them."""
    check_can_write(pipeline, chunks_file)
    doc_ids = [doc["id"] for doc in load_manifest(MANIFEST_PATH)["documents"]]
    chunks = [chunk for doc_id in doc_ids for chunk in chunk_by_id(doc_id, pipeline)]
    lines = [json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in chunks]
    # Old settings go first and new ones last, so a crash in between leaves no file
    # vouching for chunks it did not make.
    settings = json.dumps(chunk_settings(pipeline), indent=2) + "\n"
    settings_path(chunks_file).unlink(missing_ok=True)
    write_atomic(chunks_file, "".join(lines).encode())
    write_atomic(settings_path(chunks_file), settings.encode())
    return chunks


# ------------------------------------------------------------------ cli


def show(chunk: Chunk, total: int) -> None:
    print(f"id:         {chunk.id} ({total} chunks in this document)")
    print(f"title:      {chunk.title}")
    print(f"citation:   {chunk.citation} | {chunk.neutral_citation} | {chunk.decision_date}")
    print(f"section:    {chunk.section}")
    print(f"pages:      {chunk.page_start}-{chunk.page_end}", end="")
    print(f" (printed {chunk.label_start}-{chunk.label_end})")
    print(f"tokens:     {chunk.n_tokens}")
    print(f"source_url: {chunk.source_url}#page={chunk.page_start}")
    print("-" * 60)
    print(chunk.text)


def main() -> int:
    p = argparse.ArgumentParser(description="Chunk every document, or show one chunk.")
    p.add_argument("--config", type=Path, default=DEFAULT_PIPELINE, help="pipeline YAML")
    p.add_argument("--out", type=Path, help="default: data/chunks/COLLECTION.jsonl")
    p.add_argument("--show", metavar="DOC_ID", help="print one chunk instead of writing files")
    p.add_argument("--number", type=int, default=1, help="with --show, starting at 1")
    args = p.parse_args()
    pipeline = PipelineConfig.from_yaml(args.config)

    if args.show:
        chunks = chunk_by_id(args.show, pipeline)
        if not 1 <= args.number <= len(chunks):
            p.error(f"--number must be between 1 and {len(chunks)}")
        show(chunks[args.number - 1], len(chunks))
        return 0

    out = args.out or chunks_path(pipeline)
    try:
        chunks = write_chunks(pipeline, out)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"{len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents -> {out}")
    print(f"made with config {pipeline.name!r} ({args.config})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
