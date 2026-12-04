import json

import pymupdf
import pytest

from ingest.parse import clean_line, clean_text, load_metadata, parse_document


@pytest.fixture
def raw_dir(tmp_path):
    """A tiny two-page judgment: each page has one line in the header strip and one below."""
    pdf = pymupdf.open()
    for n in (1, 2):
        page = pdf.new_page(width=439, height=666)
        page.insert_text((60, 60), f"TOP {n}")
        page.insert_text((60, 120), f"BODY {n}")
    pdf.set_page_labels([{"startpage": 0, "prefix": "", "style": "D", "firstpagenum": 212}])
    pdf.save(tmp_path / "2025_1_212_213.pdf")
    meta = {
        "id": "2025_1_212_213",
        "title": "A versus B",
        "source_url": "https://example.com/a.pdf",
    }
    (tmp_path / "2025_1_212_213.json").write_text(json.dumps(meta))
    return tmp_path


def test_clean_line():
    assert clean_line("214\x08") == "214"
    assert clean_line("70.\t\xa0In   view") == "70. In view"


def test_clean_text_drops_empty_lines():
    assert clean_text("one\n \x08\n\ntwo ") == "one\ntwo"


def test_header_is_removed_except_on_first_page(raw_dir):
    first, second = parse_document("2025_1_212_213", raw_dir)
    assert first.text == "TOP 1\nBODY 1"
    assert second.text == "BODY 2"


def test_every_page_has_metadata(raw_dir):
    pages = parse_document("2025_1_212_213", raw_dir)
    assert [p.page for p in pages] == [1, 2]
    assert [p.page_label for p in pages] == ["212", "213"]
    assert {p.doc_id for p in pages} == {"2025_1_212_213"}
    assert {p.title for p in pages} == {"A versus B"}
    assert {p.source_url for p in pages} == {"https://example.com/a.pdf"}


def test_metadata_must_match_the_document(raw_dir):
    (raw_dir / "2025_1_212_213.json").write_text(json.dumps({"id": "other"}))
    with pytest.raises(ValueError):
        load_metadata("2025_1_212_213", raw_dir)
