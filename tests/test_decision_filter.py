"""Second-stage decision filtering through the provider, without live traffic."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from conftest import FakeClient, SECRETS, plugin


def gateway(scores):
    response = MagicMock(status=200, headers={"x-hindsight-decision-model": "test"})
    response.json = AsyncMock(return_value={"answers": {f"m{i}": {"noul": s} for i, s in enumerate(scores)}})
    transport = MagicMock()
    transport.return_value.__aenter__.return_value = MagicMock()
    transport.return_value.__aenter__.return_value.post.return_value.__aenter__.return_value = response
    return transport, response


def make(provider, rows, **settings):
    SECRETS["SPARK_ALL_API_KEY"] = "dummy-local"
    SECRETS["HINDSIGHT_DECISION_URL"] = "https://decision.example.org/v1/systemone"
    config = {"recall_sync": True, "recall_min_scores": {"reranker": 0.5}, "recall_prefer_observations": True,
              "recall_decision_threshold": 0.60, **settings}
    return provider(config, client=FakeClient(recall_texts=rows))[0]


def test_both_paths_batch_after_qwen_and_allow_empty(provider):
    instance = make(provider, [("first", {"reranker": 0.9}), ("low", {"reranker": 0.49}),
                               ("boundary", {"reranker": 0.5}), ("best", {"reranker": 0.8})])
    transport, response = gateway([0.599, 0.60, 0.91])
    with patch("aiohttp.ClientSession", transport):
        answer = instance.handle_tool_call("hindsight_recall", {"query": "Which day?"})
        assert "first" not in answer and "low" not in answer
        assert answer.index("best") < answer.index("boundary")
        response.json.return_value = {"answers": {f"m{i}": {"noul": 0.59} for i in range(3)}}
        assert instance.prefetch("Which day?") == ""
        assert instance.recall_status() is None
    post = transport.return_value.__aenter__.return_value.post
    assert post.call_count == 2
    args, kwargs = post.call_args
    assert args == ("https://decision.example.org/v1/systemone",)
    assert not kwargs["allow_redirects"] and kwargs["headers"]["Authorization"] == "Bearer dummy-local"
    assert transport.call_args.kwargs["trust_env"] is False
    payload = kwargs["json"]
    assert payload["model"] == "spark-decide" and payload["state"].endswith("Question: Which day?")
    assert [q["instructions"]["memory"] for q in payload["questions"].values()] == ["first", "boundary", "best"]
    assert transport.call_args.kwargs["timeout"].total == 1.5
    assert instance._decision_filter.snapshot() == {
        "successes": 2, "fallbacks": 0, "skipped_empty": 0, "candidates": 6, "kept": 2, "removed": 4,
    }
    instance.shutdown()


@pytest.mark.parametrize("scores", [[0.1], [0.1, 1, 0], [0.1, True], [0.1, "0.7"], [0.1, None],
                                    [0.1, -1], [0.1, 1.1], [0.1, float("nan")], [0.1, float("inf")],
                                    "timeout", "redirect", "missing-header", "missing-key"])
def test_fallback_preserves_whole_batch_without_leaks(provider, scores, caplog):
    instance = make(provider, [("alpha", {"reranker": 0.7}), ("beta", {"reranker": 0.5})])
    transport, response = gateway([0.2, 0.8] if isinstance(scores, str) else scores)
    if scores == "timeout":
        response.json.side_effect = asyncio.TimeoutError("dummy-local private-exception")
    elif scores == "redirect":
        response.status = 307
    elif scores == "missing-header":
        response.headers = {}
    elif scores == "missing-key":
        SECRETS.pop("SPARK_ALL_API_KEY")
    with patch("aiohttp.ClientSession", transport):
        assert [hit.text for hit in instance._recall("query")] == ["alpha", "beta"]
    assert transport.call_count == (0 if scores == "missing-key" else 1)
    assert instance._decision_filter.snapshot()["fallbacks"] == 1
    assert "dummy-local" not in caplog.text and "private-exception" not in caplog.text
    instance.shutdown()


@pytest.mark.parametrize("url", [None, "", "http://decision.example.org/score", "https:///score",
                                 "https://user@decision.example.org/score", "https://decision.example.org:99999/score",
                                 "https://decision.example.org/score?param=value", "https://decision.example.org/#x"])
def test_missing_or_invalid_profile_url_never_sends(provider, url):
    instance = make(provider, [("sample", {"reranker": 0.7})])
    if url is None:
        SECRETS.pop("HINDSIGHT_DECISION_URL")
    else:
        SECRETS["HINDSIGHT_DECISION_URL"] = url
    transport, _ = gateway([0.1])
    with patch("aiohttp.ClientSession", transport):
        assert [hit.text for hit in instance._recall("query")] == ["sample"]
        transport.assert_not_called()
    assert instance._decision_filter.snapshot()["fallbacks"] == 1
    instance.shutdown()


@pytest.mark.parametrize("threshold", [None, "", True, False, -0.1, 1.2, "nan", "invalid", {}])
def test_not_opted_in_or_invalid_never_sends(provider, threshold):
    with patch("aiohttp.ClientSession") as transport:
        instance = make(provider, [("sample", {"reranker": 0.7})], recall_decision_threshold=threshold)
        assert [hit.text for hit in instance._recall("query")] == ["sample"]
        transport.assert_not_called()
        instance.shutdown()


def test_empty_input_skips_and_equal_scores_keep_original_hits(provider):
    instance = make(provider, [("low", {"reranker": 0.2})], recall_decision_threshold="0.60")
    transport, _ = gateway([0.6, 0.6])
    mentioned = "2026-12-11T12:00:00Z"
    hits = [SimpleNamespace(text="A", occurred_start="2026-12-10T15:22:00Z", mentioned_at=mentioned),
            SimpleNamespace(text="B", mentioned_at=mentioned)]
    with patch("aiohttp.ClientSession", transport):
        assert instance._recall("absent") == []
        transport.assert_not_called()
        assert instance._decision_filter.snapshot()["skipped_empty"] == 1
        assert instance._decision_filter.apply("query", hits, plugin._run_sync) == hits
    questions = transport.return_value.__aenter__.return_value.post.call_args.kwargs["json"]["questions"]
    assert questions["m0"]["instructions"]["memory"] == "[Date: December 10, 2026 (2026-12-10)] A"
    assert questions["m1"]["instructions"]["memory"] == "[Date: December 11, 2026 (2026-12-11)] B"
    instance.shutdown()
