import anthropic
import pytest
from qdrant_client import QdrantClient

from cli import ask, ask_many, main
from ingest.embed import sync_qdrant
from tests.fakes import FakeClaude, FakeStream, error, message, mid_stream, text


@pytest.fixture
def qdrant(chunks, cache):
    client = QdrantClient(":memory:")
    sync_qdrant(client, chunks, cache)
    return client


def lines(*typed: str):
    """A stand-in for input(): returns what the reader "types", one line per call."""
    answers = iter(typed)
    return lambda prompt: next(answers)


def test_ask_streams_the_answer_then_lists_its_sources(qdrant, fake_embed, capsys):
    claude = FakeClaude(message(text("From the best passage", (0, 0, 1))))
    assert ask("text 2", 2, qdrant, claude, fake_embed) == 0
    out, err = capsys.readouterr()
    assert out.startswith("From the best passage[1]")
    assert "[1] A versus B" in out
    assert '"text 2"' in out  # the quote: passage 1 is the best match, "text 2"
    assert "Searching the judgments..." in err  # progress stays out of the answer
    assert "Searching" not in out


def test_ask_shows_the_passages_when_claude_is_unavailable(qdrant, fake_embed, capsys):
    claude = FakeClaude(
        error(anthropic.OverloadedError, 529), error(anthropic.OverloadedError, 529)
    )
    assert ask("text 2", 2, qdrant, claude, fake_embed) == 1
    out = capsys.readouterr().out
    assert "No answer: Claude is unavailable" in out
    assert "The passages closest to your question" in out
    assert "text 2" in out
    assert "Incomplete" not in out  # nothing was shown, so nothing to disown


def test_ask_disowns_a_half_streamed_answer(qdrant, fake_embed, capsys):
    broken = FakeStream(message(text("It was murder")), mid_stream("overloaded_error"), True)
    assert ask("text 2", 2, qdrant, FakeClaude(broken), fake_embed) == 1
    assert "[Incomplete: do not rely on the text above.]" in capsys.readouterr().out


def test_ask_many_answers_until_an_empty_line(qdrant, fake_embed, capsys):
    claude = FakeClaude(message(text("First", (0, 0, 1))), message(text("Second", (0, 0, 1))))
    assert ask_many(2, qdrant, claude, fake_embed, read=lines("text 2", "text 3", "")) == 0
    out = capsys.readouterr().out
    assert "First[1]" in out
    assert "Second[1]" in out
    assert len(claude.calls) == 2


def test_ask_many_stops_on_ctrl_d(qdrant, fake_embed):
    def end_of_input(prompt):
        raise EOFError

    assert ask_many(2, qdrant, FakeClaude(), fake_embed, read=end_of_input) == 0


def test_ctrl_c_during_an_answer_stops_only_that_answer(qdrant, fake_embed, capsys):
    claude = FakeClaude(KeyboardInterrupt(), message(text("Second", (0, 0, 1))))
    assert ask_many(2, qdrant, claude, fake_embed, read=lines("text 2", "text 3", "")) == 0
    out = capsys.readouterr().out
    assert "[Stopped.]" in out
    assert "Second[1]" in out  # the session carried on


def test_ask_needs_at_least_one_passage():
    with pytest.raises(SystemExit) as caught:
        main(["ask", "Was it murder?", "-k", "0"])
    assert caught.value.code == 2
