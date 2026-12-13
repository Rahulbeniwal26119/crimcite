"""Fetch a pinned, reproducible sample of Indian Supreme Court judgments.

Source: the AWS Open Data "Indian Supreme Court Judgments" dataset (CC-BY-4.0, managed by
Dattam Labs), a mirror of judgments published by the Supreme Court of India via eCourts.
The bucket is public (s3://indian-supreme-court-judgments, ap-south-1) and read anonymously
over HTTPS, so no AWS credentials are needed.

The bucket has no object versioning, so reproducibility comes from ``ingest/manifest.json``:
it pins the exact documents (S3 key, size, SHA-256) and their metadata. A normal run
downloads exactly those bytes and fails loudly if anything upstream changed.

Usage (from the repo root):
    uv run python -m ingest.fetch                     # download + verify pinned docs
    uv run python -m ingest.fetch --verify            # offline check of data/raw
    uv run python -m ingest.fetch --refresh-manifest  # re-select the sample and re-pin
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().with_name("manifest.json")
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "raw"

BUCKET = "indian-supreme-court-judgments"
BUCKET_URL = f"https://{BUCKET}.s3.ap-south-1.amazonaws.com"
REGISTRY_URL = "https://registry.opendata.aws/indian-supreme-court-judgments/"
LICENSE = "CC-BY-4.0"
ATTRIBUTION = (
    "Judgments of the Supreme Court of India, via the 'Indian Supreme Court Judgments' "
    "dataset by Dattam Labs on the AWS Open Data Registry (CC-BY-4.0)."
)

DEFAULT_YEAR = 2025
DEFAULT_COUNT = 100
DEFAULT_SEED = "grounded-rag-v1"
USER_AGENT = "crimcite-fetch/0.1"
MANIFEST_VERSION = 1

# Judgment ids look like 2025_1_81_92 (year_volume_startpage_endpage). Ids come from a
# remote listing, so they are validated before being used in any local file path.
ID_RE = re.compile(r"^\d{4}_\d+_\d+_\d+$")
PDF_KEY_RE = re.compile(
    r"^data/pdf/year=(?P<year>\d{4})/english/(?P<id>\d{4}_\d+_\d+_\d+)_EN\.pdf$"
)
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5

METADATA_COLUMNS = [
    "path",
    "title",
    "petitioner",
    "respondent",
    "judge",
    "citation",
    "case_id",
    "cnr",
    "decision_date",
    "disposal_nature",
    "court",
]

# The official case number ("CRIMINAL APPEAL No. 47/2025", "SPECIAL LEAVE PETITION (CRIMINAL)
# ...") is only present inside the scraped raw_html column; it decides the case type.
CASE_NO_RE = re.compile(r"Case No\s*:\s*(.*?)\s*\|")
CASE_TYPES = {
    "criminal": r"CRIMINAL|\bCRL\b",
    "civil": r"CIVIL",
    "all": r".*",
}
DEFAULT_CASE_TYPE = "criminal"


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class S3Object:
    key: str
    size: int
    etag: str


# --------------------------------------------------------------------------- helpers


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pdf_key(year: int, doc_id: str) -> str:
    return f"data/pdf/year={year}/english/{doc_id}_EN.pdf"


def metadata_key(year: int) -> str:
    return f"metadata/parquet/year={year}/metadata.parquet"


def object_url(key: str) -> str:
    return f"{BUCKET_URL}/{key}"


def check_id(doc_id: str) -> str:
    if not ID_RE.fullmatch(doc_id):
        raise FetchError(f"refusing unexpected document id {doc_id!r}")
    return doc_id


def iso_date(ddmmyyyy: str) -> str:
    """'02-01-2025' -> '2025-01-02'; anything unparseable is returned unchanged."""
    try:
        return datetime.strptime(ddmmyyyy.strip(), "%d-%m-%Y").date().isoformat()
    except ValueError:
        return ddmmyyyy.strip()


def select_ids(ids: list[str], count: int, seed: str) -> list[str]:
    """Deterministic pseudo-random sample: rank ids by sha256(seed:id), take the first count.

    Spreads the sample across the whole year (unlike "first N keys"), and the result only
    changes if the candidate set itself changes.
    """
    ranked = sorted(set(ids), key=lambda i: sha256_hex(f"{seed}:{i}".encode()))
    return sorted(ranked[:count])


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def dump_json(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n").encode()


# --------------------------------------------------------------------------- network


def make_client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(60.0, connect=15.0),
        follow_redirects=False,
        limits=httpx.Limits(max_connections=16),
    )


def http_get(client: httpx.Client, url: str, params: dict[str, str] | None = None) -> bytes:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.get(url, params=params)
        except httpx.TransportError as exc:
            if attempt == MAX_ATTEMPTS:
                raise FetchError(f"GET {url} failed: {exc}") from exc
        else:
            if resp.status_code == 200:
                return resp.content
            if resp.status_code not in RETRY_STATUSES or attempt == MAX_ATTEMPTS:
                raise FetchError(f"GET {url} -> HTTP {resp.status_code}")
        time.sleep(min(2 ** (attempt - 1), 10))
    raise AssertionError("unreachable")


def list_objects(client: httpx.Client, prefix: str) -> list[S3Object]:
    """Anonymous S3 ListObjectsV2 with pagination."""
    objects: list[S3Object] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        root = ET.fromstring(http_get(client, BUCKET_URL + "/", params=params))
        for item in root.findall("s3:Contents", S3_NS):
            objects.append(
                S3Object(
                    key=item.findtext("s3:Key", "", S3_NS),
                    size=int(item.findtext("s3:Size", "0", S3_NS)),
                    etag=item.findtext("s3:ETag", "", S3_NS).strip('"'),
                )
            )
        if root.findtext("s3:IsTruncated", "false", S3_NS) != "true":
            return objects
        token = root.findtext("s3:NextContinuationToken", None, S3_NS)
        if not token:
            raise FetchError("truncated S3 listing without a continuation token")


def load_metadata(parquet_bytes: bytes) -> dict[str, dict[str, str]]:
    import pyarrow.parquet as pq  # only needed when (re)building the manifest

    table = pq.read_table(io.BytesIO(parquet_bytes), columns=[*METADATA_COLUMNS, "raw_html"])
    rows: dict[str, dict[str, str]] = {}
    for row in table.to_pylist():
        doc_id = (row.get("path") or "").strip()
        if ID_RE.fullmatch(doc_id) and doc_id not in rows:
            rows[doc_id] = {k: (row.get(k) or "").strip() for k in METADATA_COLUMNS}
            rows[doc_id]["case_no"] = case_number(row.get("raw_html") or "")
    return rows


def case_number(raw_html: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw_html))
    m = CASE_NO_RE.search(text)
    return m.group(1).strip() if m else ""


# --------------------------------------------------------------------------- manifest


def doc_metadata(row: dict[str, str]) -> dict[str, Any]:
    return {
        "title": row["title"],
        "petitioner": row["petitioner"],
        "respondent": row["respondent"],
        "citation": row["citation"],
        "neutral_citation": row["case_id"],
        "case_no": row["case_no"],
        "cnr": row["cnr"],
        "decision_date": iso_date(row["decision_date"]),
        "bench": [j.strip() for j in row["judge"].split(",") if j.strip()],
        "disposal_nature": row["disposal_nature"],
        "court": row["court"] or "Supreme Court of India",
    }


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FetchError(f"{path} not found; run with --refresh-manifest to create it")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise FetchError(f"unsupported manifest_version in {path}")
    for doc in manifest["documents"]:
        check_id(doc["id"])
        if doc["key"] != pdf_key(manifest["selection"]["year"], doc["id"]):
            raise FetchError(f"manifest key {doc['key']!r} does not match id {doc['id']!r}")
    return manifest


def refresh_manifest(
    client: httpx.Client,
    path: Path,
    out_dir: Path,
    year: int,
    count: int,
    seed: str,
    case_type: str,
    workers: int,
) -> dict[str, Any]:
    print(f"listing s3://{BUCKET}/data/pdf/year={year}/english/ ...")
    listing: dict[str, S3Object] = {}
    for obj in list_objects(client, f"data/pdf/year={year}/english/"):
        m = PDF_KEY_RE.fullmatch(obj.key)
        if m and int(m["year"]) == year:
            listing[m["id"]] = obj

    print(f"downloading {metadata_key(year)} ...")
    parquet = http_get(client, object_url(metadata_key(year)))
    metadata = load_metadata(parquet)

    type_re = re.compile(CASE_TYPES[case_type], re.IGNORECASE)
    candidates = [
        i
        for i in listing
        if i in metadata and metadata[i]["title"] and type_re.search(metadata[i]["case_no"])
    ]
    if len(candidates) < count:
        raise FetchError(f"only {len(candidates)} {case_type} candidates for {year}, need {count}")
    chosen = select_ids(candidates, count, seed)
    print(
        f"{len(listing)} PDFs, {len(metadata)} metadata rows, "
        f"{len(candidates)} {case_type} candidates"
    )
    print(f"selected {len(chosen)} with seed {seed!r}; downloading to pin hashes ...")

    def pin(doc_id: str) -> dict[str, Any]:
        obj = listing[doc_id]
        data = http_get(client, object_url(obj.key))
        if len(data) != obj.size:
            raise FetchError(f"{obj.key}: got {len(data)} bytes, listing says {obj.size}")
        write_atomic(out_dir / f"{doc_id}.pdf", data)  # so the fetch that follows is all cache hits
        return {
            "id": doc_id,
            "key": obj.key,
            "size": obj.size,
            "sha256": sha256_hex(data),
            "s3_etag": obj.etag,
            "metadata": doc_metadata(metadata[doc_id]),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        documents = list(pool.map(pin, chosen))

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "corpus": "Indian Supreme Court judgments (English)",
        "license": LICENSE,
        "attribution": ATTRIBUTION,
        "pinned_on": datetime.now(UTC).date().isoformat(),
        "source": {
            "registry": REGISTRY_URL,
            "bucket": f"s3://{BUCKET}",
            "bucket_url": BUCKET_URL,
            "metadata_key": metadata_key(year),
            "metadata_sha256": sha256_hex(parquet),
        },
        "selection": {
            "year": year,
            "language": "english",
            "case_type": case_type,
            "case_type_rule": f"official case number matches /{CASE_TYPES[case_type]}/i",
            "count": count,
            "seed": seed,
            "method": "rank candidate ids by sha256(f'{seed}:{id}'), keep the first `count`",
            "candidates": len(candidates),
        },
        "documents": documents,
    }
    write_atomic(path, dump_json(manifest))
    print(f"wrote {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")
    return manifest


# --------------------------------------------------------------------------- fetch / verify


def sidecar(doc: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Per-document metadata next to the PDF: what chunking and citation steps read."""
    return {
        "id": doc["id"],
        **doc["metadata"],
        "source_url": object_url(doc["key"]),
        "pdf": f"{doc['id']}.pdf",
        "sha256": doc["sha256"],
        "license": manifest["license"],
        "attribution": manifest["attribution"],
    }


def file_ok(path: Path, doc: dict[str, Any]) -> bool:
    return path.is_file() and sha256_hex(path.read_bytes()) == doc["sha256"]


def fetch(client: httpx.Client, manifest: dict[str, Any], out_dir: Path, workers: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    def get_one(doc: dict[str, Any]) -> tuple[str, str]:
        pdf_path = out_dir / f"{doc['id']}.pdf"
        status = "cached"
        if not file_ok(pdf_path, doc):
            try:
                data = http_get(client, object_url(doc["key"]))
            except FetchError as exc:
                return doc["id"], f"error: {exc}"
            digest = sha256_hex(data)
            if digest != doc["sha256"]:
                pinned = doc["sha256"]
                return doc["id"], f"sha256 mismatch: upstream {digest[:12]}, pinned {pinned[:12]}"
            write_atomic(pdf_path, data)
            status = "downloaded"
        write_atomic(out_dir / f"{doc['id']}.json", dump_json(sidecar(doc, manifest)))
        return doc["id"], status

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(get_one, manifest["documents"]))

    counts: dict[str, int] = {}
    failures = [(i, s) for i, s in results if s not in ("cached", "downloaded")]
    for _, s in results:
        key = s if s in ("cached", "downloaded") else "failed"
        counts[key] = counts.get(key, 0) + 1
    total_mb = sum(d["size"] for d in manifest["documents"]) / 1e6
    print(
        f"{len(results) - len(failures)}/{len(results)} documents ok "
        f"({counts.get('downloaded', 0)} downloaded, {counts.get('cached', 0)} cached, "
        f"{total_mb:.1f} MB) -> {out_dir}"
    )
    for doc_id, msg in failures:
        print(f"  FAILED {doc_id}: {msg}", file=sys.stderr)
    if failures:
        print(
            "Upstream data no longer matches the manifest. Re-run with --refresh-manifest to "
            "re-pin (this changes the corpus), or restore the pinned files.",
            file=sys.stderr,
        )
    return 1 if failures else 0


def verify(manifest: dict[str, Any], out_dir: Path) -> int:
    bad = []
    for doc in manifest["documents"]:
        if not file_ok(out_dir / f"{doc['id']}.pdf", doc):
            bad.append(f"{doc['id']}.pdf")
        if not (out_dir / f"{doc['id']}.json").is_file():
            bad.append(f"{doc['id']}.json")
    n = len(manifest["documents"])
    if bad:
        print(f"{len(bad)} problem(s) in {out_dir}: {', '.join(bad[:10])}", file=sys.stderr)
        return 1
    print(f"verified {n}/{n} documents in {out_dir} against the manifest")
    return 0


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="download directory")
    p.add_argument("--workers", type=int, default=8)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="offline check, no network")
    mode.add_argument("--refresh-manifest", action="store_true", help="re-select and re-pin")
    p.add_argument("--year", type=int, default=DEFAULT_YEAR, help="with --refresh-manifest")
    p.add_argument("--count", type=int, default=DEFAULT_COUNT, help="with --refresh-manifest")
    p.add_argument("--seed", default=DEFAULT_SEED, help="with --refresh-manifest")
    p.add_argument(
        "--case-type",
        choices=sorted(CASE_TYPES),
        default=DEFAULT_CASE_TYPE,
        help="with --refresh-manifest",
    )
    args = p.parse_args(argv)

    try:
        if args.verify:
            return verify(load_manifest(args.manifest), args.out)
        with make_client() as client:
            if args.refresh_manifest:
                refresh_manifest(
                    client,
                    args.manifest,
                    args.out,
                    args.year,
                    args.count,
                    args.seed,
                    args.case_type,
                    args.workers,
                )
            return fetch(client, load_manifest(args.manifest), args.out, args.workers)
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
