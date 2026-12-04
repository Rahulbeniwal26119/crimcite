"""Extract clean text, page by page, from judgment PDFs.

Usage (from the repo root):
    uv run python -m ingest.parse 2025_10_212_252 --page 2
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pymupdf

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Running headers sit in the top strip of every page except the first.
HEADER_BOTTOM = 85

# Invisible control characters the PDFs put next to page numbers and in some text.
CONTROL_CHARS = str.maketrans("", "", "\x07\x08")


@dataclass(frozen=True)
class Page:
    doc_id: str
    title: str
    source_url: str
    page: int  # position in the PDF, starting at 1 (works in links as #page=N)
    page_label: str  # printed S.C.R. page number, the one lawyers cite
    text: str


def clean_line(line: str) -> str:
    """Remove control characters and collapse tabs, non-breaking spaces, etc."""
    return " ".join(line.translate(CONTROL_CHARS).split())


def clean_text(raw: str) -> str:
    """Clean every line and drop the empty ones."""
    lines = (clean_line(line) for line in raw.splitlines())
    return "\n".join(line for line in lines if line)


def extract_text(page: pymupdf.Page) -> str:
    """Text of one page without its running header."""
    area = pymupdf.Rect(page.rect)  # a copy, so we can move its top edge
    if page.number > 0:
        area.y0 = HEADER_BOTTOM
    return clean_text(page.get_text("text", clip=area))


def load_metadata(doc_id: str, raw_dir: Path = RAW_DIR) -> dict:
    """Read the JSON file that ingest.fetch saved next to the PDF."""
    meta = json.loads((raw_dir / f"{doc_id}.json").read_text(encoding="utf-8"))
    if meta["id"] != doc_id:
        raise ValueError(f"{doc_id}.json belongs to {meta['id']!r}")
    return meta


def parse_document(doc_id: str, raw_dir: Path = RAW_DIR) -> list[Page]:
    """Every page of one judgment, with the metadata needed to cite it."""
    meta = load_metadata(doc_id, raw_dir)
    with pymupdf.open(raw_dir / f"{doc_id}.pdf") as pdf:
        return [
            Page(
                doc_id=meta["id"],
                title=meta["title"],
                source_url=meta["source_url"],
                page=page.number + 1,
                page_label=page.get_label(),
                text=extract_text(page),
            )
            for page in pdf
        ]


def main() -> None:
    p = argparse.ArgumentParser(description="Print one parsed page, to check it by eye.")
    p.add_argument("doc_id", help="for example 2025_10_212_252")
    p.add_argument("--page", type=int, default=1, help="PDF page number, starting at 1")
    args = p.parse_args()

    pages = parse_document(args.doc_id)
    if not 1 <= args.page <= len(pages):
        p.error(f"--page must be between 1 and {len(pages)}")
    page = pages[args.page - 1]
    print(f"doc_id:     {page.doc_id}")
    print(f"title:      {page.title}")
    print(f"page:       {page.page} of {len(pages)} (printed page {page.page_label})")
    print(f"source_url: {page.source_url}#page={page.page}")
    print("-" * 60)
    print(page.text)


if __name__ == "__main__":
    main()
