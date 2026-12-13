from copy import deepcopy

import pytest

from evals.cost import estimate_cost


def run():
    call = {
        "model": "gpt-6-luna",
        "token_usage": {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 1_000_000,
            "completion_tokens_details": {"reasoning_tokens": 500_000},
            "prompt_tokens_details": {"cached_tokens": 200_000, "cache_write_tokens": 300_000},
        },
    }
    return {
        "complete": True,
        "settings": {
            "answer_provider": "openai",
            "judge_provider": "openai",
            "answer_openai_base_url": "https://api.openai.com/v1",
            "judge_openai_base_url": "https://api.openai.com/v1",
        },
        "questions": [{"answer": deepcopy(call), "judgment": deepcopy(call)}],
    }


def test_cost_uses_disjoint_input_categories_and_includes_reasoning_once():
    result = estimate_cost(run())
    # 0.5M ordinary * .10 + .2M reads * .01 + .3M writes * .125 + 1M output * .50.
    assert result["stages"]["answer"]["estimated_usd"] == 0.5895
    assert result["estimated_total_usd"] == 1.179


@pytest.mark.parametrize("problem", ["old_run", "other_model", "other_endpoint", "bad_usage"])
def test_cost_refuses_missing_details_unpriced_models_and_inconsistent_usage(problem):
    record = run()
    if problem == "old_run":
        record["questions"][0]["answer"]["token_usage"] = None
    elif problem == "other_model":
        record["questions"][0]["answer"]["model"] = "other-model"
    elif problem == "other_endpoint":
        record["settings"]["answer_openai_base_url"] = "https://compatible.example/v1"
    else:
        record["questions"][0]["answer"]["token_usage"]["prompt_tokens"] = 1
    with pytest.raises(ValueError):
        estimate_cost(record)


def test_partial_cost_reports_only_completed_calls_and_marks_coverage():
    record = run()
    record["complete"] = False
    record["questions"][0]["judgment"] = None
    result = estimate_cost(record)
    assert not result["run_complete"]
    assert result["stages"]["judgment"]["calls"] == 0
    assert result["estimated_total_usd"] == 0.5895
