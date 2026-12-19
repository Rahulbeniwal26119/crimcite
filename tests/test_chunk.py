import json
import re
from dataclasses import replace
from itertools import pairwise

import pytest

from config import ChunkerConfig, default_pipeline
from ingest.chunk import (
    add_overlap,
    check,
    check_can_write,
    check_chunks_match,
    chunk_document,
    chunk_settings,
    pack,
    paragraph_starts,
    settings_path,
    split_long,
    to_token,
)
from ingest.parse import Page

BASELINE = ChunkerConfig(name="paragraph", size=800, overlap=100)

META = {
    "citation": "[2025] 1 S.C.R. 212",
    "neutral_citation": "2025 INSC 1",
    "case_no": "CRIMINAL APPEAL No. 1/2025",
    "decision_date": "2025-01-01",
}


def words(text):
    """A pretend tokenizer, one token per word, so tests need no download."""
    return [m.span() for m in re.finditer(r"\S+", text)]


def make_pages(*texts):
    return [
        Page("2025_1_212_213", "A versus B", "https://example.com/a.pdf", n, str(211 + n), text)
        for n, text in enumerate(texts, 1)
    ]


def test_ignores_lists_inside_a_paragraph():
    text = "1. One\n2. Two\n1. list\n2. list\n3. Three"
    assert paragraph_starts(text) == [0, 7, 30]


def test_numbering_can_start_at_two():
    assert paragraph_starts("First\n2. Two\n3. Three") == [6, 13]


def test_to_token_when_a_token_starts_on_the_newline():
    # "para." and "\n70": the second token starts one character before the number
    assert to_token(6, [(0, 5), (5, 8)]) == 1


def test_split_long():
    assert split_long(1260, 2160, 700) == [(1260, 1960), (1960, 2160)]
    assert split_long(0, 700, 700) == [(0, 700)]


def test_worked_example():
    units = [(0, 500), (500, 510), (510, 710), (710, 1010), (1010, 1260), (1260, 2160)]
    units.append((2160, 2310))
    pieces = [piece for unit in units for piece in split_long(*unit, 700)]
    packed = pack(pieces, judgment=500, new_tokens=700)
    assert packed == [(0, 500), (500, 1010), (1010, 1260), (1260, 1960), (1960, 2310)]
    assert add_overlap(packed, judgment=500, overlap=100) == [
        (0, 500),
        (500, 1010),
        (910, 1260),
        (1160, 1960),
        (1860, 2310),
    ]


def test_span_swallowed_by_the_next_overlap_is_dropped():
    spans = [(0, 500), (500, 580), (580, 1280)]
    assert add_overlap(spans, judgment=500, overlap=100) == [(0, 500), (500, 1280)]


def test_chunks_carry_pages_section_and_metadata():
    pages = make_pages(
        "Headnote text.", "Judgment / Order of the Supreme Court\n1. Facts.", "2. Law."
    )
    headnote, judgment = chunk_document(pages, META, BASELINE, words)
    assert (headnote.section, headnote.text) == ("headnote", "Headnote text.")
    assert (headnote.page_start, headnote.page_end) == (1, 1)
    assert judgment.section == "judgment"
    assert judgment.text.startswith("Judgment / Order") and judgment.text.endswith("2. Law.")
    assert (judgment.page_start, judgment.page_end) == (2, 3)
    assert (judgment.label_start, judgment.label_end) == ("213", "214")
    assert judgment.id == "2025_1_212_213:0002"
    assert judgment.title == "A versus B"
    assert judgment.source_url == "https://example.com/a.pdf"
    assert judgment.citation == META["citation"]


def test_long_text_is_covered_with_overlap():
    body = " ".join(f"w{n}" for n in range(2000))
    pages = make_pages("Headnote.", f"Judgment / Order of the Supreme Court\n{body}")
    _, *chunks = chunk_document(pages, META, BASELINE, words)
    assert all(c.n_tokens <= 800 for c in chunks)
    for before, after in pairwise(chunks):
        assert before.text.split()[-100:] == after.text.split()[:100]
    assert chunks[-1].text.endswith("w1999")


def test_missing_judgment_line_fails():
    with pytest.raises(ValueError, match="Judgment / Order"):
        chunk_document(make_pages("Only a headnote."), META, BASELINE, words)


def test_missing_metadata_fails():
    pages = make_pages("Headnote.", "Judgment / Order of the Supreme Court\n1. Facts.")
    chunk = chunk_document(pages, META, BASELINE, words)[0]
    with pytest.raises(ValueError, match="missing title"):
        check(replace(chunk, title=""), 800)


def test_a_smaller_config_makes_smaller_chunks_with_its_overlap():
    body = " ".join(f"w{n}" for n in range(2000))
    pages = make_pages("Headnote.", f"Judgment / Order of the Supreme Court\n{body}")
    small = ChunkerConfig(name="paragraph", size=300, overlap=50)
    _, *chunks = chunk_document(pages, META, small, words)
    assert all(c.n_tokens <= 300 for c in chunks)
    for before, after in pairwise(chunks):
        assert before.text.split()[-50:] == after.text.split()[:50]
    assert chunks[-1].text.endswith("w1999")
    _, *baseline_chunks = chunk_document(pages, META, BASELINE, words)
    assert len(chunks) > len(baseline_chunks)


# ------------------------------------------------------------------ which settings made a file


def test_chunks_made_with_the_config_pass(tmp_path):
    path = tmp_path / "chunks.jsonl"
    settings_path(path).write_text(json.dumps(chunk_settings(default_pipeline())))
    check_chunks_match(default_pipeline(), path)


def test_chunks_made_another_way_are_refused(tmp_path):
    path = tmp_path / "chunks.jsonl"
    settings_path(path).write_text(json.dumps(chunk_settings(default_pipeline())))
    smaller = default_pipeline().model_copy(
        update={"name": "small", "chunker": BASELINE.model_copy(update={"size": 400})}
    )
    with pytest.raises(ValueError, match="not with config 'small'"):
        check_chunks_match(smaller, path)


def test_chunks_without_a_settings_file_are_refused(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        check_chunks_match(default_pipeline(), tmp_path / "chunks.jsonl")


def test_a_config_cannot_replace_chunks_other_settings_made(tmp_path):
    path = tmp_path / "chunks.jsonl"
    check_can_write(default_pipeline(), path)  # nothing there yet
    settings_path(path).write_text(json.dumps(chunk_settings(default_pipeline())))
    check_can_write(default_pipeline(), path)  # the same settings may rewrite it
    smaller = default_pipeline().model_copy(
        update={"name": "small", "chunker": BASELINE.model_copy(update={"size": 400})}
    )
    with pytest.raises(ValueError, match="its own collection"):
        check_can_write(smaller, path)
