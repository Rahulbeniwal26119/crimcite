"""Answer a question with Claude, citing the passages search found.

Each passage goes to Claude as a custom content document cut into sentences, so a citation
points at the exact sentences behind a claim. The quotes shown come from our own copy of
those sentences, never from the model.

generate() streams the answer: words reach on_text as Claude writes them. Run it from the
command line with cli.py:
    uv run --env-file .env python cli.py ask "Is a confession made to the police admissible?"
"""

import logging
import re
import textwrap
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import anthropic
from anthropic.types.beta import BetaMessage, BetaTextCitation
from qdrant_client import QdrantClient

from ingest.chunk import Chunk
from ingest.embed import EmbedFn, connect, embed_texts
from retrieve.search import Hit, search

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-5-5"  # $2 / $10 per million input / output tokens
BACKUP_MODEL = "claude-opus-5-5"  # only when MODEL keeps failing: own capacity, twice the price
EFFORT = "medium"  # how hard it thinks; "low" is faster. Let the eval set decide.
MAX_TOKENS = 16000  # thinking counts toward it, not only the answer
# With this beta and fallbacks="default", a decline is re-run on a model the API picks,
# inside the same call. For Sonnet 5.5 that covers only some kinds of decline.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Worth one more try on BACKUP_MODEL once the SDK's own retries are used up. Anything
# else (a malformed request, a wrong key) would fail the same way on any model.
UNAVAILABLE = (
    anthropic.APIConnectionError,  # includes timeouts
    anthropic.RateLimitError,  # 429: each model has its own limits
    anthropic.InternalServerError,  # 5xx, including 529 overloaded
)
# An error in the middle of a stream comes after the HTTP status (200) was sent, so the SDK
# raises a plain APIStatusError for it: recognise those by the error type in the body.
UNAVAILABLE_TYPES = {"overloaded_error", "api_error", "rate_limit_error"}

SYSTEM = """\
You answer questions about Indian criminal law from passages of Supreme Court judgments. \
Readers check every claim against the judgment, so an unsupported statement does real harm.

- Use only the passages. Do not add facts, cases, sections or holdings from your own \
knowledge, even ones you are sure of.
- Cite every statement of law or fact, including dates, numbers and outcomes.
- If the passages do not answer the question, or answer only part of it, say so plainly and \
say what is missing. Never guess.
- Each passage says whether it is from a headnote, written by the law reporter, or from the \
court's judgment. Prefer the court's own words, and say when a point rests only on a headnote.
- Name the case each point comes from.
- Start with a direct answer in a sentence or two, then the reasoning.
- The answer is shown as plain text in a terminal: no Markdown, so no asterisks, hashes or \
headings, and no HTML or XML tags such as <span>. Use short paragraphs, and number the points \
when there are several."""


# ------------------------------------------------------------------ sentences

OPENERS = "\"'\u201c\u2018(["  # straight and curly opening quotes, brackets
CLOSERS = "\"'\u201d\u2019)\\]"  # their closing partners (] escaped for a regex set)

# A full stop, ? or !, maybe closing quotes or brackets, then space and what can start a
# sentence: a capital, a digit, or a list marker like "a.", "b)", "(iv)".
SENTENCE_START = rf"(?!\[Para)(?:[{re.escape(OPENERS)}]?[A-Z0-9]|\(?[a-z]{{1,4}}[.)]\s)"
SENTENCE_END = re.compile(rf"(\S*)[.?!][{CLOSERS}]*\s+(?={SENTENCE_START})")
# Headnotes end each point with where the court says it: "... death. [Para 69(a)]". The
# reference closes that point, so cut after it rather than before.
PARA_REF = re.compile(r"\[Paras? [^\]\n]*\]\s+")
# Headnotes join their points with dashes, not full stops: "... failure \u2013 The injuries ...".
# Cutting there lets a citation point at one point instead of the whole headnote.
DASH_BREAK = re.compile(r"\s\u2013\s+(?=[A-Z])")
# Words that take a full stop without ending the sentence: "s. 307", "No. 5578", "Ors. v."
# Lower case, without the full stop.
ABBREVIATIONS = frozenset(
    {
        "addl", "anr", "appl", "approx", "art", "arts", "asst", "ch", "cl", "co", "const",
        "corp", "cf", "cr", "crl", "dept", "dist", "distt", "dr", "dt", "etc", "ex", "exs",
        "fig", "govt", "insp", "j", "jj", "jr", "ld", "ltd", "md", "misc", "mohd", "mr", "mrs",
        "ms", "no", "nos", "ors", "p", "para", "paras", "pp", "pvt", "r", "rr", "rs", "s",
        "sec", "secs", "sh", "shri", "smt", "sr", "ss", "st", "supp", "v", "viz", "vol", "vs",
    }
    | {"ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii"}  # list markers: "ii. The"
)  # fmt: skip


def is_abbreviation(word: str) -> bool:
    """For the word before a full stop: initials (J.B), short forms (Ex.P), or a known one."""
    word = word.lstrip(OPENERS)
    return len(word) <= 1 or "." in word or word.lower() in ABBREVIATIONS


def sentences(text: str) -> list[str]:
    """The text cut into sentences, each on one line: the smallest pieces Claude can cite.

    A wrong cut costs little, because a citation can span several pieces. Nothing is lost:
    joined with spaces, the pieces are the text with its line breaks turned into spaces.
    """
    cuts = {m.end() for m in SENTENCE_END.finditer(text) if not is_abbreviation(m[1])}
    cuts |= {m.end() for m in PARA_REF.finditer(text)}
    cuts |= {m.end() for m in DASH_BREAK.finditer(text)}
    bounds = [0, *sorted(cuts), len(text)]
    pieces = (text[start:end] for start, end in pairwise(bounds))
    return [" ".join(piece.split()) for piece in pieces if piece.strip()]


# ------------------------------------------------------------------ the request


def context(hit: Hit) -> str:
    """What Claude should know about a passage. Claude reads it but never cites it."""
    c = hit.chunk
    kind = (
        "Headnote, written by the law reporter, not the court"
        if c.section == "headnote"
        else "From the judgment of the court"
    )
    facts = [
        "Supreme Court of India",
        "; ".join(filter(None, [c.citation, c.neutral_citation])),
        c.case_no,
        f"Decided {c.decision_date}",
        kind,
        f"PDF pages {c.page_start}-{c.page_end} (reported pages {c.label_start}-{c.label_end})",
    ]
    return ". ".join(filter(None, facts)) + "."


def document(hit: Hit) -> dict:
    """One passage as a custom content document: each sentence is a text block."""
    return {
        "type": "document",
        "source": {
            "type": "content",
            "content": [{"type": "text", "text": s} for s in sentences(hit.chunk.text)],
        },
        "title": hit.chunk.title,  # comes back on each citation as document_title
        "context": context(hit),
        "citations": {"enabled": True},  # on every document: the API refuses a mix
    }


def request(question: str, hits: list[Hit]) -> dict:
    """Everything sent to Claude except the model."""
    content = [*(document(hit) for hit in hits), {"type": "text", "text": question}]
    return {
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": content}],  # passages first, question last
        "output_config": {"effort": EFFORT},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }


# ------------------------------------------------------------------ the answer


@dataclass(frozen=True)
class Quote:
    source: int  # which passage, from 1: hits[source - 1]
    text: str  # the cited sentences, word for word


@dataclass(frozen=True)
class Part:
    """A stretch of the answer and the quotes behind it (none for linking words)."""

    text: str
    quotes: tuple[Quote, ...] = ()

    @property
    def sources(self) -> list[int]:
        return sorted({quote.source for quote in self.quotes})


@dataclass(frozen=True)
class Answer:
    question: str
    parts: tuple[Part, ...]
    hits: tuple[Hit, ...]
    model: str  # the model that wrote it: a fallback may have stepped in
    complete: bool  # False if it ran out of tokens part way
    input_tokens: int
    output_tokens: int
    seconds: float  # from asking to the last word
    first_words: float | None = None  # from asking to the first word: how long it felt stuck
    token_usage: dict | None = None  # original API usage, including cache details when reported

    @property
    def text(self) -> str:
        return "".join(part.text for part in self.parts)

    @property
    def sources(self) -> list[int]:
        return sorted({source for part in self.parts for source in part.sources})


class AnswerUnavailable(Exception):
    """No answer this time. The passages search found, if any, can still be shown.

    partial is True when some of the answer was already streamed: the reader must be told
    to disregard it.
    """

    def __init__(self, reason: str, hits: list[Hit], partial: bool = False):
        super().__init__(reason)
        self.hits = hits
        self.partial = partial


def quote(citation: BetaTextCitation, passages: list[list[str]]) -> Quote:
    """Our own copy of the sentences a citation points at, after checking it points inside."""
    if citation.type != "content_block_location":
        raise ValueError(f"unexpected citation type {citation.type!r}")
    doc, start, end = citation.document_index, citation.start_block_index, citation.end_block_index
    if not (0 <= doc < len(passages) and 0 <= start < end <= len(passages[doc])):
        raise ValueError(f"citation outside the passages: document {doc}, blocks {start}-{end}")
    return Quote(source=doc + 1, text=" ".join(passages[doc][start:end]))  # end is exclusive


def parse(
    response: BetaMessage,
    question: str,
    hits: list[Hit],
    seconds: float,
    first_words: float | None = None,
) -> Answer:
    """Claude's reply as answer parts with their quotes."""
    passages = [sentences(hit.chunk.text) for hit in hits]  # the blocks document() sent
    parts = tuple(
        Part(block.text, tuple(quote(c, passages) for c in block.citations or ()))
        for block in response.content
        if block.type == "text"  # skips thinking, and the marker a fallback leaves
    )
    return Answer(
        question=question,
        parts=parts,
        hits=tuple(hits),
        model=response.model,
        complete=response.stop_reason != "max_tokens",
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        seconds=seconds,
        first_words=first_words,
    )


# ------------------------------------------------------------------ asking


def make_client() -> anthropic.Anthropic:
    """Finds ANTHROPIC_API_KEY, or an `ant auth login` sign-in, by itself.

    The SDK retries overloads, rate limits and dropped connections with growing waits;
    four retries is about 8 seconds of waiting before generate() tries BACKUP_MODEL.
    """
    return anthropic.Anthropic(max_retries=4, timeout=120)


def unavailable(error: anthropic.APIError) -> bool:
    """Whether another model might succeed where this one failed."""
    return isinstance(error, UNAVAILABLE) or (
        isinstance(error, anthropic.APIStatusError) and error.type in UNAVAILABLE_TYPES
    )


Show = Callable[[str], None]


def ignore(_: str) -> None:
    """The default for on_text and on_status: show nothing."""


def markers(citations: Sequence[BetaTextCitation] | None) -> str:
    """ "[2][3]" after a stretch that cites passages 2 and 3; "" after one citing nothing."""
    return "".join(f"[{n}]" for n in sorted({c.document_index + 1 for c in citations or ()}))


def stream_reply(
    claude: anthropic.Anthropic, model: str, body: dict, on_text: Show, on_status: Show
) -> BetaMessage:
    """One request, streamed. on_text gets the answer as Claude writes it, with markers after
    each cited stretch; on_status gets short notes on what Claude is doing meanwhile."""
    with claude.beta.messages.stream(model=model, **body) as stream:
        for event in stream:
            if event.type == "content_block_start":
                if event.content_block.type == "thinking":
                    on_status("Claude is thinking...")
                elif event.content_block.type == "fallback":
                    on_status("The model declined; a fallback model carries on from here.")
            elif event.type == "text":
                on_text(event.text)
            elif event.type == "content_block_stop" and event.content_block.type == "text":
                on_text(markers(event.content_block.citations))  # citations are known by now
        return stream.get_final_message()


def generate(
    claude: anthropic.Anthropic,
    question: str,
    hits: list[Hit],
    on_text: Show = ignore,
    on_status: Show = ignore,
    *,
    model: str = MODEL,
) -> Answer:
    """Claude's cited answer from these passages, streamed to on_text as it is written.

    Raises AnswerUnavailable when there is nothing to answer from, when Claude declines,
    or when both models are unavailable, so the caller can show the passages instead.
    """
    if not hits:
        raise AnswerUnavailable("search found no passages to answer from", hits)
    body = request(question, hits)
    start = time.perf_counter()
    first_words: list[float] = []  # when the first text arrived, once it has

    def show(text: str) -> None:
        if text and not first_words:
            first_words.append(time.perf_counter() - start)
        on_text(text)

    try:
        response = stream_reply(claude, model, body, show, on_status)
    except anthropic.APIError as error:
        if not unavailable(error):
            raise  # a bad request or a wrong key: another model would fail the same way
        if first_words:  # starting again would show the reader the answer twice
            reason = f"Claude stopped part way ({type(error).__name__})"
            raise AnswerUnavailable(reason, hits, partial=True) from error
        log.warning("%s failed (%s), trying %s", model, type(error).__name__, BACKUP_MODEL)
        try:
            response = stream_reply(claude, BACKUP_MODEL, body, show, on_status)
        except anthropic.APIError as backup_error:
            if not unavailable(backup_error):
                raise
            reason = f"Claude is unavailable right now ({type(backup_error).__name__})"
            raise AnswerUnavailable(reason, hits, partial=bool(first_words)) from backup_error
    seconds = time.perf_counter() - start

    if response.stop_reason == "refusal":  # still declined after any server-side fallback
        category = response.stop_details.category if response.stop_details else None
        reason = f"Claude declined to answer (category: {category})"
        raise AnswerUnavailable(reason, hits, partial=bool(first_words))
    return parse(response, question, hits, seconds, first_words[0] if first_words else None)


def answer(
    question: str,
    k: int = 5,
    *,
    qdrant: QdrantClient | None = None,
    claude: anthropic.Anthropic | None = None,
    embed: EmbedFn = embed_texts,
) -> Answer:
    """Search, then answer from the k best passages."""
    hits = search(qdrant if qdrant is not None else connect(), question, k, embed)
    return generate(claude if claude is not None else make_client(), question, hits)


# ------------------------------------------------------------------ showing it

QUOTE_WRAP = textwrap.TextWrapper(100, initial_indent="    ", subsequent_indent="     ")


def marked_text(answer: Answer) -> str:
    """The answer with [n] after each stretch citing passage n: what streaming showed."""
    return "".join(part.text + "".join(f"[{s}]" for s in part.sources) for part in answer.parts)


def render(answer: Answer) -> str:
    """The whole answer at once, for when it was not streamed."""
    return marked_text(answer).strip() + "\n\n" + render_sources(answer)


def pages(chunk: Chunk) -> str:
    """ "page 64 (printed 899)", or "pages 64-65 (printed 899-900)" for a range."""
    if chunk.page_start == chunk.page_end:
        return f"page {chunk.page_start} (printed {chunk.label_start})"
    return (
        f"pages {chunk.page_start}-{chunk.page_end} (printed {chunk.label_start}-{chunk.label_end})"
    )


def render_sources(answer: Answer) -> str:
    """Any warnings, then each cited passage with its quotes, then the time and tokens."""
    lines = []
    if not answer.complete:
        lines += ["(Cut off: the answer reached the length limit.)", ""]
    if not answer.sources:
        lines += ["WARNING: no citations. Nothing in this answer is backed by a passage.", ""]
    for number in answer.sources:
        hit = answer.hits[number - 1]
        c = hit.chunk
        lines.append(f"[{number}] {c.title}")
        lines.append(f"    {c.citation} | {c.decision_date} | {c.section} | {pages(c)}")
        lines.append(f"    {hit.url}")
        quotes = [q.text for p in answer.parts for q in p.quotes if q.source == number]
        for text in dict.fromkeys(quotes):  # each quote once, in order
            lines.append(QUOTE_WRAP.fill(f'"{text}"'))
        lines.append("")
    first = f"first words after {answer.first_words:.1f} s, " if answer.first_words else ""
    lines.append(
        f"{answer.model} | {first}done in {answer.seconds:.1f} s | "
        f"{answer.input_tokens:,} tokens in, {answer.output_tokens:,} out"
    )
    return "\n".join(lines)
