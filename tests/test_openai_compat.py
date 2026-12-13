import json
from dataclasses import replace

import httpx2
import openai
import pytest
from pydantic import ValidationError

from evals.metrics import judge_answer_openai
from evals.schema import EvalQuestion
from generate.answer import AnswerUnavailable
from generate.openai_compat import generate_openai
from ingest.chunk import Chunk
from retrieve.search import Hit
from tests.conftest import make_chunk
from tests.test_evals import answerable, unanswerable


def completion(data, *, model="test-model", finish_reason="stop", refusal=None, usage=True):
    return {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(data),
                    "refusal": refusal,
                },
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 64},
        }
        if usage
        else None,
    }


def mock_client(data, **kwargs):
    calls = []

    def handler(request):
        assert str(request.url) == "https://compatible.example/v1/chat/completions"
        calls.append(json.loads(request.content))
        return httpx2.Response(200, json=completion(data, **kwargs))

    client = openai.OpenAI(
        api_key="test-key",
        base_url="https://compatible.example/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return client, calls


def passage():
    return Hit(0.8, replace(Chunk(**make_chunk(1)), text="The appeal succeeds. Bail is granted."))


def candidate(**span):
    return {
        "parts": [
            {
                "text": "Bail was granted.",
                "quotes": [
                    {
                        "source": 1,
                        "sentence": 1,
                        **span,
                    }
                ],
            }
        ]
    }


@pytest.mark.parametrize("mode", ["json_schema", "json_object", "text"])
def test_openai_generation_preserves_local_quotes_and_supports_output_modes(mode):
    client, calls = mock_client(candidate())
    with client:
        result = generate_openai(
            client,
            "Was bail granted?",
            [passage()],
            model="test-model",
            output_mode=mode,
            token_parameter="max_tokens",
        )
    assert result.text == "Bail was granted."
    assert result.parts[0].quotes[0].text == "Bail is granted."
    assert result.parts[0].quotes[0].source == 1
    assert result.sources == [1]
    assert result.model == "test-model"
    assert (result.input_tokens, result.output_tokens) == (100, 20)
    assert result.token_usage["prompt_tokens_details"]["cached_tokens"] == 64
    assert result.complete
    call = calls[0]
    assert call["model"] == "test-model"
    assert call["max_tokens"] == 16000
    assert "max_completion_tokens" not in call
    if mode == "text":
        assert "response_format" not in call
    else:
        assert call["response_format"]["type"] == mode
        if mode == "json_schema":
            spans = call["response_format"]["json_schema"]["schema"]["$defs"]["CitationSpan"][
                "anyOf"
            ]
            assert spans[0]["properties"]["source"]["enum"] == [1]
            assert spans[0]["properties"]["sentence"]["enum"] == [0, 1]
    data = json.loads(call["messages"][1]["content"])
    assert data["passages"][0]["sentences"][1] == {"index": 1, "text": "Bail is granted."}
    assert "gold_answer" not in data


@pytest.mark.parametrize(
    "span",
    [
        {"source": 0},
        {"source": 2},
        {"sentence": -1},
        {"sentence": 2},
        {"sentence": 100},
    ],
)
def test_openai_generation_rejects_citations_outside_local_passages(span):
    client, _ = mock_client(candidate(**span))
    with client, pytest.raises(ValueError, match="outside"):
        generate_openai(client, "Bail?", [passage()], model="test-model")


@pytest.mark.parametrize(
    "options",
    [
        {"finish_reason": "length"},
        {"finish_reason": "content_filter"},
        {"refusal": "Cannot comply."},
        {"usage": False},
    ],
)
def test_openai_generation_rejects_incomplete_refused_and_unauditable_replies(options):
    client, _ = mock_client(candidate(), **options)
    with client, pytest.raises(ValueError):
        generate_openai(client, "Bail?", [passage()], model="test-model")


def test_openai_generation_rejects_empty_answers_and_no_context():
    client, calls = mock_client({"parts": []})
    with client:
        with pytest.raises(AnswerUnavailable):
            generate_openai(client, "Bail?", [], model="test-model")
        assert calls == []
        with pytest.raises(ValueError, match="empty answer"):
            generate_openai(client, "Bail?", [passage()], model="test-model")


@pytest.mark.parametrize("is_answerable", [True, False])
def test_openai_judge_uses_the_same_rubric_and_question_specific_schema(is_answerable):
    question = EvalQuestion.model_validate(answerable() if is_answerable else unanswerable())
    verdict = {
        "correct": False if is_answerable else None,
        "abstained": True,
        "reason": "Candidate declines the requested answer.",
    }
    client, calls = mock_client(verdict)
    with client:
        result = judge_answer_openai(
            client, question, "The passages do not answer this.", model="test-model"
        )
    assert result.grade.abstained
    assert result.grade.correct == verdict["correct"]
    assert result.token_usage["prompt_tokens_details"]["cached_tokens"] == 64
    call = calls[0]
    schema = call["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["properties"]["correct"]["type"] == (
        "boolean" if is_answerable else "null"
    )
    assert call["max_completion_tokens"] == 2048
    data = json.loads(call["messages"][1]["content"])
    assert data["gold_answer"] == question.gold_answer
    assert data["evidence"] == question.evidence


def test_openai_judge_validates_json_mode_and_does_not_score_api_errors():
    client, _ = mock_client({"correct": None, "abstained": True, "reason": "Wrong type."})
    with client, pytest.raises(ValidationError):
        judge_answer_openai(
            client,
            EvalQuestion.model_validate(answerable()),
            "Not covered.",
            model="test-model",
            output_mode="json_object",
        )

    def unauthorized(request):
        return httpx2.Response(401, json={"error": {"message": "Invalid test credential."}})

    with (
        openai.OpenAI(
            api_key="test-key",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(unauthorized)),
        ) as client,
        pytest.raises(openai.AuthenticationError),
    ):
        judge_answer_openai(
            client,
            EvalQuestion.model_validate(unanswerable()),
            "Not covered.",
            model="test-model",
        )
