"""Stand-ins for the Anthropic client and its replies, so tests need no key or network.

Replies are built with the SDK's own types, so a test can't pass on a shape the real API
never sends.
"""

from types import SimpleNamespace

import anthropic
import httpx
from anthropic.types.beta import BetaMessage

from generate.answer import MODEL

URL = "https://api.anthropic.com/v1/messages"


def message(*content, stop_reason="end_turn", stop_details=None, model=MODEL) -> BetaMessage:
    """A reply shaped exactly like the API's, checked by the SDK's own types."""
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": list(content),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    )


def text(words: str, *cited: tuple[int, int, int]) -> dict:
    """A text block citing (document, start block, end block) for each tuple."""
    citations = [
        {
            "type": "content_block_location",
            "cited_text": "copied by the API",
            "document_index": doc,
            "document_title": "A versus B",
            "start_block_index": start,
            "end_block_index": end,
        }
        for doc, start, end in cited
    ]
    return {"type": "text", "text": words, "citations": citations or None}


def error(kind: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    response = httpx.Response(status, request=httpx.Request("POST", URL))
    return kind("pretend", response=response, body=None)


def mid_stream(kind: str) -> anthropic.APIStatusError:
    """An error event inside a stream: the status was already 200, so the SDK can't classify it."""
    response = httpx.Response(200, request=httpx.Request("POST", URL))
    body = {"type": "error", "error": {"type": kind, "message": "pretend"}}
    return anthropic.APIStatusError("pretend", response=response, body=body)


def events(reply: BetaMessage):
    """The stream events the SDK would give for this reply, each text in two pieces."""
    for block in reply.content:
        yield SimpleNamespace(type="content_block_start", content_block=block)
        if block.type == "text":
            middle = len(block.text) // 2
            yield SimpleNamespace(type="text", text=block.text[:middle])
            yield SimpleNamespace(type="text", text=block.text[middle:])
        yield SimpleNamespace(type="content_block_stop", content_block=block)


class FakeStream:
    """Stands in for the SDK's stream. With an error, it breaks after the first piece of text
    (after_text) or before anything arrives."""

    def __init__(self, reply: BetaMessage, error: Exception | None = None, after_text=False):
        self.reply, self.error, self.after_text = reply, error, after_text

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def __iter__(self):
        for event in events(self.reply):
            if self.error and not self.after_text:
                raise self.error
            yield event
            if self.error and event.type == "text":
                raise self.error

    def get_final_message(self) -> BetaMessage:
        return self.reply


class FakeClaude:
    """Stands in for anthropic.Anthropic: streams the replies in order. An exception is raised
    as the request is made; a FakeStream is used as it is."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):  # Ctrl-C (KeyboardInterrupt) too
            raise reply
        return reply if isinstance(reply, FakeStream) else FakeStream(reply)
