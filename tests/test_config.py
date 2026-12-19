import json
from pathlib import Path

import pytest
import yaml

from config import DEFAULT_PIPELINE, PipelineConfig, _choice, _whole_number, default_pipeline


def test_unset_uses_the_default(monkeypatch):
    monkeypatch.delenv("CRIMCITE_TEST_NUMBER", raising=False)
    assert _whole_number("CRIMCITE_TEST_NUMBER", 16) == 16


def test_set_value_wins(monkeypatch):
    monkeypatch.setenv("CRIMCITE_TEST_NUMBER", "8")
    assert _whole_number("CRIMCITE_TEST_NUMBER", 16) == 8


@pytest.mark.parametrize("bad", ["sixteen", "0", "-4"])
def test_bad_values_fail_loudly(monkeypatch, bad):
    monkeypatch.setenv("CRIMCITE_TEST_NUMBER", bad)
    with pytest.raises(ValueError, match="CRIMCITE_TEST_NUMBER"):
        _whole_number("CRIMCITE_TEST_NUMBER", 16)


def test_device_choice_is_checked(monkeypatch):
    monkeypatch.setenv("CRIMCITE_TEST_DEVICE", "GPU")
    with pytest.raises(ValueError, match="one of auto, cuda, cpu"):
        _choice("CRIMCITE_TEST_DEVICE", "auto", ("auto", "cuda", "cpu"))


def test_device_choice_ignores_case(monkeypatch):
    monkeypatch.setenv("CRIMCITE_TEST_DEVICE", " CPU ")
    assert _choice("CRIMCITE_TEST_DEVICE", "auto", ("auto", "cuda", "cpu")) == "cpu"


# ------------------------------------------------------------------ pipeline configs

BASELINE_RUN = Path(__file__).parent.parent / "evals" / "results" / "baseline_2026-12-13.json"


def baseline_data() -> dict:
    return yaml.safe_load(DEFAULT_PIPELINE.read_text())


def write_config(tmp_path, data) -> Path:
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_baseline_config_is_what_the_baseline_run_recorded():
    pipeline = PipelineConfig.from_yaml(DEFAULT_PIPELINE)
    recorded = json.loads(BASELINE_RUN.read_text())["settings"]
    assert pipeline.retrieval.search == recorded["search"]
    assert pipeline.collection == recorded["collection"]
    assert pipeline.embedder.model == recorded["embedding_model"]
    assert pipeline.embedder.revision == recorded["embedding_revision"]
    assert pipeline.retrieval.top_k == recorded["retrieval_k"]
    assert pipeline.retrieval.answer_k == recorded["answer_k"]
    # Not in the run's settings (its corpus hash covers them), so stated here: B0's chunks.
    assert (pipeline.chunker.name, pipeline.chunker.size, pipeline.chunker.overlap) == (
        "paragraph",
        800,
        100,
    )


def test_default_pipeline_is_the_baseline_file():
    assert default_pipeline() == PipelineConfig.from_yaml(DEFAULT_PIPELINE)


def test_a_misspelt_key_fails(tmp_path):
    data = baseline_data()
    data["chunker"]["overlpa"] = data["chunker"].pop("overlap")
    with pytest.raises(ValueError, match="overlpa"):
        PipelineConfig.from_yaml(write_config(tmp_path, data))


def test_a_missing_key_fails_rather_than_taking_a_default(tmp_path):
    data = baseline_data()
    del data["retrieval"]["answer_k"]
    with pytest.raises(ValueError, match="answer_k"):
        PipelineConfig.from_yaml(write_config(tmp_path, data))


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("chunker", {"size": 100, "overlap": 100}, "overlap .* less than size"),
        ("chunker", {"size": 0}, "greater than or equal to 1"),
        ("retrieval", {"top_k": 5, "answer_k": 6}, "must not exceed top_k"),
        ("retrieval", {"search": "hybrid"}, "dense"),
        ("embedder", {"revision": "main"}, "pattern"),
    ],
)
def test_impossible_settings_fail(tmp_path, section, values, message):
    data = baseline_data()
    data[section].update(values)
    with pytest.raises(ValueError, match=message):
        PipelineConfig.from_yaml(write_config(tmp_path, data))


def test_errors_name_the_file(tmp_path):
    with pytest.raises(ValueError, match=r"none\.yaml"):
        PipelineConfig.from_yaml(tmp_path / "none.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("chunker: [unclosed")
    with pytest.raises(ValueError, match=r"bad\.yaml"):
        PipelineConfig.from_yaml(bad)


@pytest.mark.parametrize("name", ["chunks/../x", "Chunks", "chunks bge", ""])
def test_a_collection_name_must_also_be_a_safe_file_name(tmp_path, name):
    data = baseline_data()
    data["collection"] = name
    with pytest.raises(ValueError, match="collection"):
        PipelineConfig.from_yaml(write_config(tmp_path, data))
