import json

import pytest

from ingest import fetch


def test_select_ids_is_deterministic_and_order_independent():
    ids = [f"2025_1_{i}_{i + 5}" for i in range(50)]
    a = fetch.select_ids(ids, 10, "seed")
    b = fetch.select_ids(list(reversed(ids)), 10, "seed")
    assert a == b
    assert len(a) == 10
    assert a == sorted(a)


def test_select_ids_depends_on_seed():
    ids = [f"2025_1_{i}_{i + 5}" for i in range(50)]
    assert fetch.select_ids(ids, 10, "a") != fetch.select_ids(ids, 10, "b")


@pytest.mark.parametrize("bad", ["../etc/passwd", "2025_1_2", "2025_1_2_3.pdf", "", "a_b_c_d"])
def test_check_id_rejects_unsafe_ids(bad):
    with pytest.raises(fetch.FetchError):
        fetch.check_id(bad)


def test_iso_date():
    assert fetch.iso_date("02-01-2025") == "2025-01-02"
    assert fetch.iso_date("garbage") == "garbage"


def test_pinned_manifest_is_consistent():
    manifest = fetch.load_manifest(fetch.MANIFEST_PATH)
    docs = manifest["documents"]
    sel = manifest["selection"]
    assert len(docs) == sel["count"] == len({d["id"] for d in docs})
    assert all(len(d["sha256"]) == 64 for d in docs)
    assert all(d["metadata"]["title"] and d["metadata"]["citation"] for d in docs)


def test_verify_detects_tampering(tmp_path):
    data = b"%PDF-1.4 fake"
    doc = {
        "id": "2025_1_1_2",
        "key": fetch.pdf_key(2025, "2025_1_1_2"),
        "size": len(data),
        "sha256": fetch.sha256_hex(data),
        "metadata": {},
    }
    manifest = {"documents": [doc], "license": "x", "attribution": "y"}
    (tmp_path / "2025_1_1_2.pdf").write_bytes(data)
    (tmp_path / "2025_1_1_2.json").write_text(json.dumps({}))
    assert fetch.verify(manifest, tmp_path) == 0
    (tmp_path / "2025_1_1_2.pdf").write_bytes(data + b"!")
    assert fetch.verify(manifest, tmp_path) == 1
