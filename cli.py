"""crimcite on the command line: cited answers from Supreme Court criminal judgments.

Usage (from the repo root, with Qdrant running: docker compose up -d):
    uv run --env-file .env python cli.py ask "Is a confession made to the police admissible?"
    uv run --env-file .env python cli.py ask       # several questions; the model loads once
    uv run --env-file .env python cli.py ask "..." -k 8

Answers stream as Claude writes them. Progress notes go to stderr, so
`cli.py ask "..." > answer.txt` saves only the answer.
"""

import argparse
import logging
import sys
import warnings
from collections.abc import Callable

import anthropic
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

import config
from generate.answer import AnswerUnavailable, generate, make_client, render_sources
from ingest.embed import DEFAULT, EmbedFn, connect, embed_texts, load_model
from retrieve.search import search, show


def status(message: str) -> None:
    """Progress notes go to stderr, so saving the answer to a file leaves them out."""
    print(message, file=sys.stderr, flush=True)


def write(text: str) -> None:
    print(text, end="", flush=True)  # flush, or the words arrive in bursts


def ask(
    question: str,
    k: int,
    qdrant: QdrantClient,
    claude: anthropic.Anthropic,
    embed: EmbedFn = embed_texts,
) -> int:
    """Answer one question: search, stream Claude's answer, then list the sources.

    Returns 0 when answered, 1 when not; then the closest passages are shown instead.
    """
    status("Searching the judgments...")
    hits = search(qdrant, question, k, embed)
    status(f"Asking Claude, with the {len(hits)} closest passages...\n")
    try:
        result = generate(claude, question, hits, on_text=write, on_status=status)
    except AnswerUnavailable as error:
        if error.partial:
            print("\n\n[Incomplete: do not rely on the text above.]")
        print(f"No answer: {error}")
        if error.hits:
            print("\nThe passages closest to your question:\n")
        for rank, hit in enumerate(error.hits, 1):
            show(rank, hit, full=False)
        return 1
    print("\n")
    print(render_sources(result))
    return 0


def ask_many(
    k: int,
    qdrant: QdrantClient,
    claude: anthropic.Anthropic,
    embed: EmbedFn = embed_texts,
    read: Callable[[str], str] = input,
) -> int:
    """Question after question, until an empty line or Ctrl-D (or Ctrl-C at the prompt).

    Ctrl-C while an answer streams stops that answer only.
    """
    print("Ask about Supreme Court criminal judgments. Empty line or Ctrl-D to quit.")
    while True:
        try:
            question = read("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        try:
            ask(question, k, qdrant, claude, embed)
        except KeyboardInterrupt:
            print("\n[Stopped.]")


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="cli.py", description="Cited answers from Supreme Court criminal judgments."
    )
    commands = p.add_subparsers(dest="command", required=True)
    ask_command = commands.add_parser("ask", help="answer a question, citing the judgments")
    ask_command.add_argument("question", nargs="?", help="leave out to ask several in a row")
    ask_command.add_argument(
        "-k", type=int, default=5, help="how many passages Claude sees (default 5)"
    )
    args = p.parse_args(argv)
    if args.k < 1:
        p.error("-k must be at least 1")
    logging.basicConfig(format="%(message)s")  # shows a switch to the backup model

    # When Qdrant is down its client warns about versions; the message below says it plainly.
    warnings.filterwarnings("ignore", "Failed to obtain server version")
    try:
        claude, qdrant = make_client(), connect()
        collection = DEFAULT.collection
        if not qdrant.collection_exists(collection):  # checked first: loading the model is slow
            return fail(f"Qdrant has no {collection!r} collection. Fill it: python -m ingest.embed")
        status("Loading the search model...")
        load_model()
        if args.question:
            return ask(args.question, args.k, qdrant, claude)
        return ask_many(args.k, qdrant, claude)
    except ResponseHandlingException:
        return fail(f"Can't reach Qdrant at {config.QDRANT_URL}. Start it: docker compose up -d")
    except anthropic.CredentialsError:
        return fail(
            "No Claude credentials. Put ANTHROPIC_API_KEY in .env and run with "
            "`uv run --env-file .env ...`, or sign in once with `ant auth login`."
        )
    except anthropic.AuthenticationError:
        return fail("Claude rejected the API key (401). Check ANTHROPIC_API_KEY in .env.")
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130  # the usual exit code after Ctrl-C


if __name__ == "__main__":
    sys.exit(main())
