"""Estimate standard GPT-6 Luna API cost from an eval's recorded usage.

    uv run python -m evals.cost evals/results/baseline_2026-12-13.json

Prices checked 2026-12-13. This is a usage-based estimate, not an invoice; it excludes
ingestion, local compute, hosting, and earlier/failed API calls absent from the checkpoint.
Other models or compatible endpoints need their own pricing rather than these rates.
"""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

PRICE_SOURCE = "https://developers.openai.com/api/docs/models/gpt-6-luna"
CACHE_SOURCE = "https://developers.openai.com/api/docs/guides/prompt-caching"
RATES = {"uncached_input": "0.10", "cache_read": "0.01", "cache_write": "0.125", "output": "0.50"}


def estimate_cost(record: dict) -> dict:
    result = {
        "model": "gpt-6-luna",
        "currency": "USD",
        "pricing_checked": "2026-12-13",
        "price_source": PRICE_SOURCE,
        "cache_source": CACHE_SOURCE,
        "usd_per_million_tokens": RATES.copy(),
        "run_complete": record["complete"],
        "stages": {},
    }
    total = Decimal(0)
    for stage, role in (("answer", "answer"), ("judgment", "judge")):
        settings = record["settings"]
        if settings.get(f"{role}_provider") != "openai" or (
            settings.get(f"{role}_openai_base_url", "").rstrip("/") != "https://api.openai.com/v1"
        ):
            raise ValueError("these prices apply only to the standard OpenAI API")
        counts = dict.fromkeys(RATES, 0)
        calls = 0
        for row in record["questions"]:
            call = row[stage]
            if call is None:
                continue
            if call["model"] != "gpt-6-luna":
                raise ValueError(f"no recorded prices for {call['model']!r}")
            usage = call.get("token_usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            if not {"cached_tokens", "cache_write_tokens"} <= details.keys():
                raise ValueError("missing cache usage details; cannot reconstruct this run's cost")
            reads, writes = details["cached_tokens"], details["cache_write_tokens"]
            prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
            values = (prompt, output, reads, writes)
            if any(type(n) is not int or n < 0 for n in values) or reads + writes > prompt:
                raise ValueError("invalid token usage")
            counts["uncached_input"] += prompt - reads - writes
            counts["cache_read"] += reads
            counts["cache_write"] += writes
            # completion_tokens already includes reasoning; do not charge it twice.
            counts["output"] += output
            calls += 1
        cost = sum(Decimal(counts[key]) * Decimal(rate) for key, rate in RATES.items()) / 1_000_000
        result["stages"][stage] = {"calls": calls, "tokens": counts, "estimated_usd": float(cost)}
        total += cost
    result["estimated_total_usd"] = float(total)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    data = args.run.read_bytes()
    try:
        result = estimate_cost(json.loads(data))
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    result["run_path"] = str(args.run)
    result["run_sha256"] = hashlib.sha256(data).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
