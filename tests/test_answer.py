from dataclasses import replace

import anthropic
import pytest
from qdrant_client import QdrantClient

from generate.answer import (
    BACKUP_MODEL,
    MODEL,
    AnswerUnavailable,
    answer,
    generate,
    marked_text,
    pages,
    parse,
    render,
    request,
    sentences,
    unavailable,
)
from ingest.chunk import Chunk
from ingest.embed import sync_qdrant
from retrieve.search import Hit
from tests.conftest import make_chunk
from tests.fakes import FakeClaude, FakeStream, error, message, mid_stream, text

DASH = chr(0x2013)  # the en dash headnotes use between points


def hit(number: int, text: str, section: str = "judgment") -> Hit:
    chunk = replace(Chunk(**make_chunk(number)), text=text, section=section)
    return Hit(score=0.5, chunk=chunk)


@pytest.fixture
def hits():
    return [
        hit(
            1,
            f"Penal Code, 1860 {DASH} s.300 {DASH} Held: The injury was fatal. [Para 66]",
            "headnote",
        ),
        hit(2, "The victim died after nine months.\nThe High Court\nwas wrong. So we allow it."),
    ]


# ------------------------------------------------------------------ sentences


def test_sentences_cut_at_full_stops_but_not_after_abbreviations():
    text = "See s. 307 and No. 5578 of Rs. 500. Ex.P. 07 was signed by J.B. Pardiwala. Done."
    assert sentences(text) == [
        "See s. 307 and No. 5578 of Rs. 500.",
        "Ex.P. 07 was signed by J.B. Pardiwala.",
        "Done.",
    ]


def test_sentences_keep_closing_quotes_and_para_references_with_their_sentence():
    text = "He said “Possible.” Death followed. [Para 69(a)] Penal Code, 1860"
    assert sentences(text) == [
        "He said “Possible.”",
        "Death followed. [Para 69(a)]",
        "Penal Code, 1860",
    ]


def test_sentences_cut_headnotes_at_dashes_before_a_capital():
    text = f"Penal Code, 1860 {DASH} s.300 {DASH} Held: The injury was fatal {DASH} The appeal"
    assert sentences(text) == [
        f"Penal Code, 1860 {DASH} s.300 {DASH}",  # no cut before "s.300": lower case
        f"Held: The injury was fatal {DASH}",
        "The appeal",
    ]


def test_sentences_start_at_list_markers_so_each_principle_can_be_cited():
    text = "Keep in mind. a. If fatal, murder. b. If not, less. (iv) Last. ii. Also."
    assert sentences(text) == [
        "Keep in mind.",
        "a. If fatal, murder.",
        "b. If not, less.",
        "(iv) Last.",
        "ii. Also.",
    ]


def test_sentences_lose_nothing_but_line_breaks():
    text = "The victim\ndied. The High\nCourt erred.  So we\nallow it.\n"
    assert " ".join(sentences(text)) == " ".join(text.split())
    assert sentences("no full stop at all") == ["no full stop at all"]


# ------------------------------------------------------------------ the request


def test_request_sends_each_passage_as_a_cited_document_before_the_question(hits):
    body = request("Was it murder?", hits)
    *documents, question = body["messages"][0]["content"]
    assert question == {"type": "text", "text": "Was it murder?"}
    assert len(documents) == 2
    assert all(d["citations"] == {"enabled": True} for d in documents)  # the API refuses a mix
    blocks = [block["text"] for block in documents[1]["source"]["content"]]
    assert blocks == [
        "The victim died after nine months.",
        "The High Court was wrong.",
        "So we allow it.",
    ]
    assert "law reporter" in documents[0]["context"]  # a headnote is flagged as such
    assert "law reporter" not in documents[1]["context"]
    assert "[2025] 1 S.C.R. 212" in documents[1]["context"]


def test_request_opts_into_server_side_fallback(hits):
    body = request("Was it murder?", hits)
    assert body["fallbacks"] == "default"
    assert body["betas"] == ["server-side-fallback-2026-07-01"]
    assert "model" not in body  # generate() picks it, so the backup can reuse the body
    assert "temperature" not in body  # Sonnet 5.5 rejects non-default values


# ------------------------------------------------------------------ parsing


def test_citations_become_our_own_copy_of_the_cited_sentences(hits):
    reply = message(
        {"type": "thinking", "thinking": "", "signature": "sig"},
        text("It was murder: "),
        text("the High Court was wrong", (1, 1, 3)),
        text("."),
    )
    result = parse(reply, "Was it murder?", hits, seconds=1.0)
    assert result.text == "It was murder: the High Court was wrong."
    quote = result.parts[1].quotes[0]
    assert quote.source == 2  # document 1 is the second passage
    assert quote.text == "The High Court was wrong. So we allow it."  # end block 3 excluded
    assert result.sources == [2]
    assert result.complete
    assert (result.model, result.input_tokens, result.output_tokens) == (MODEL, 100, 20)


def test_a_citation_outside_the_passages_is_an_error(hits):
    reply = message(text("Wrong", (1, 2, 9)))
    with pytest.raises(ValueError, match="outside the passages"):
        parse(reply, "q", hits, seconds=1.0)


def test_an_answer_cut_off_by_max_tokens_is_marked_incomplete(hits):
    reply = message(text("It was", (0, 0, 1)), stop_reason="max_tokens")
    assert not parse(reply, "q", hits, seconds=1.0).complete


# ------------------------------------------------------------------ asking


def test_generate_asks_the_main_model(hits):
    claude = FakeClaude(message(text("Yes", (0, 0, 1))))
    result = generate(claude, "Was it murder?", hits)
    assert [call["model"] for call in claude.calls] == [MODEL]
    assert result.sources == [1]


def test_generate_tries_the_backup_model_when_the_main_one_is_unavailable(hits):
    reply = message(text("Yes", (0, 0, 1)), model=BACKUP_MODEL)
    claude = FakeClaude(error(anthropic.OverloadedError, 529), reply)
    result = generate(claude, "Was it murder?", hits)
    assert [call["model"] for call in claude.calls] == [MODEL, BACKUP_MODEL]
    assert claude.calls[0]["messages"] == claude.calls[1]["messages"]
    assert result.model == BACKUP_MODEL


def test_generate_gives_up_with_the_passages_when_both_models_are_unavailable(hits):
    claude = FakeClaude(error(anthropic.OverloadedError, 529), error(anthropic.RateLimitError, 429))
    with pytest.raises(AnswerUnavailable, match="unavailable") as caught:
        generate(claude, "Was it murder?", hits)
    assert caught.value.hits == hits  # so the caller can still show them


def test_a_bad_request_is_not_retried_on_another_model(hits):
    claude = FakeClaude(error(anthropic.BadRequestError, 400))
    with pytest.raises(anthropic.BadRequestError):
        generate(claude, "Was it murder?", hits)
    assert len(claude.calls) == 1


def test_a_refusal_gives_the_passages_instead(hits):
    refusal = {"type": "refusal", "category": "general_harms", "explanation": "declined"}
    claude = FakeClaude(message(stop_reason="refusal", stop_details=refusal))
    with pytest.raises(AnswerUnavailable, match="general_harms") as caught:
        generate(claude, "Was it murder?", hits)
    assert caught.value.hits == hits
    assert not caught.value.partial  # nothing was shown, so nothing to take back


# ------------------------------------------------------------------ streaming


def test_the_answer_streams_in_pieces_with_markers_after_cited_stretches(hits):
    reply = message(text("It was murder"), text(" as held", (1, 1, 2)), text("."))
    pieces: list[str] = []
    result = generate(FakeClaude(reply), "Was it murder?", hits, on_text=pieces.append)
    assert "".join(pieces) == marked_text(result) == "It was murder as held[2]."
    assert len([p for p in pieces if p]) > 3  # it arrived bit by bit, not all at the end
    assert result.first_words is not None
    assert result.first_words <= result.seconds


def test_thinking_is_reported_so_the_wait_does_not_look_stuck(hits):
    reply = message({"type": "thinking", "thinking": "", "signature": "sig"}, text("Yes"))
    notes: list[str] = []
    generate(FakeClaude(reply), "Was it murder?", hits, on_status=notes.append)
    assert notes == ["Claude is thinking..."]


def test_an_overload_mid_stream_before_any_text_moves_to_the_backup_model(hits):
    thinking = message({"type": "thinking", "thinking": "", "signature": "sig"}, text("No"))
    broken = FakeStream(thinking, mid_stream("overloaded_error"))
    claude = FakeClaude(broken, message(text("Yes", (0, 0, 1)), model=BACKUP_MODEL))
    pieces: list[str] = []
    result = generate(claude, "Was it murder?", hits, on_text=pieces.append)
    assert [call["model"] for call in claude.calls] == [MODEL, BACKUP_MODEL]
    assert "".join(pieces) == "Yes[1]"  # the reader saw only the backup's answer
    assert result.model == BACKUP_MODEL


def test_an_overload_after_text_was_shown_is_not_started_again(hits):
    broken = FakeStream(message(text("It was murder")), mid_stream("overloaded_error"), True)
    claude = FakeClaude(broken)
    with pytest.raises(AnswerUnavailable, match="part way") as caught:
        generate(claude, "Was it murder?", hits, on_text=lambda _: None)
    assert caught.value.partial  # the half answer on screen must be disowned
    assert len(claude.calls) == 1  # a second answer would repeat the first half


def test_a_refusal_after_some_text_marks_that_text_as_partial(hits):
    refusal = {"type": "refusal", "category": "general_harms", "explanation": "declined"}
    claude = FakeClaude(message(text("It was"), stop_reason="refusal", stop_details=refusal))
    with pytest.raises(AnswerUnavailable) as caught:
        generate(claude, "Was it murder?", hits, on_text=lambda _: None)
    assert caught.value.partial


def test_errors_inside_a_stream_are_recognised_by_their_type():
    assert unavailable(mid_stream("overloaded_error"))
    assert unavailable(mid_stream("api_error"))
    assert not unavailable(mid_stream("invalid_request_error"))
    assert unavailable(error(anthropic.OverloadedError, 529))
    assert not unavailable(error(anthropic.AuthenticationError, 401))


def test_no_passages_means_no_call():
    claude = FakeClaude()
    with pytest.raises(AnswerUnavailable, match="no passages"):
        generate(claude, "Was it murder?", [])
    assert claude.calls == []


def test_answer_searches_then_answers_from_the_hits(chunks, cache, fake_embed):
    qdrant = QdrantClient(":memory:")
    sync_qdrant(qdrant, chunks, cache)
    claude = FakeClaude(message(text("From text 2", (0, 0, 1))))
    result = answer("text 2", k=2, qdrant=qdrant, claude=claude, embed=fake_embed)
    assert result.hits[0].chunk.id == "2025_1_212_213:0002"  # the best match is passage 1
    first_document = claude.calls[0]["messages"][0]["content"][0]
    assert first_document["source"]["content"] == [{"type": "text", "text": "text 2"}]


# ------------------------------------------------------------------ rendering


def test_render_marks_cited_text_and_lists_each_source_with_its_quotes(hits):
    reply = message(text("It was murder"), text(" as the court held", (1, 1, 2)), text("."))
    shown = render(parse(reply, "q", hits, seconds=2.5))
    assert shown.startswith("It was murder as the court held[2].")
    assert "[2] A versus B" in shown
    assert "https://example.com/a.pdf#page=2" in shown
    assert '"The High Court was wrong."' in shown
    assert "[1]" not in shown  # passage 1 was not cited, so it is not listed
    assert "WARNING" not in shown


def test_render_gives_one_page_or_a_range():
    one = hit(4, "Text.").chunk  # make_chunk gives page_start == page_end
    assert pages(one) == "page 4 (printed 215)"
    two = replace(one, page_end=5, label_end="216")
    assert pages(two) == "pages 4-5 (printed 215-216)"


def test_render_warns_when_nothing_is_cited(hits):
    shown = render(parse(message(text("Trust me.")), "q", hits, seconds=1.0))
    assert "WARNING: no citations" in shown
