"""The API in the cluster, with a stand-in for the model server behind it."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import qa
from serve.gateway import create_app

DOC = ["The rent is EUR 900.", "The tenant is Ana Keller."]
ASK = {"lang": "en", "title": "Lease", "sentences": DOC, "question": "Who is the tenant?"}
GOOD_HEALTH = {"ok": True, "adapter_sha256": "abc123", "waiting": 0}


def client(upstream, **kw):
    """upstream: function(httpx.Request) -> httpx.Response, standing in for the model server."""
    app = create_app("http://model", transport=httpx.MockTransport(upstream), **kw)
    return TestClient(app)


def answering(output, seen=None):
    def upstream(request):
        if request.url.path == "/health":
            return httpx.Response(200, json=GOOD_HEALTH)
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json={"output": output, "batch_size": 4, "waited_ms": 3, "ran_ms": 200})
    return upstream


def test_ask_sends_the_training_prompt_and_returns_a_checked_answer():
    seen = []
    with client(answering("[2] The tenant is Ana Keller.", seen)) as c:
        r = c.post("/ask", json=ASK)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answer" and body["sentence"] == 2 and body["quote"] == "The tenant is Ana Keller."
    assert body["raw"] == "[2] The tenant is Ana Keller." and body["batch_size"] == 4
    assert seen[0]["prompt"] == qa.build_prompt("en", "Lease", DOC, "Who is the tenant?")


def test_a_quote_the_document_does_not_contain_is_marked_unverified():
    with client(answering("[2] The tenant is Ana Meier.")) as c:
        assert c.post("/ask", json=ASK).json()["status"] == "unverified"


def test_a_bad_request_is_a_422_with_the_reason_and_never_reaches_the_model():
    seen = []
    with client(answering("x", seen)) as c:
        r = c.post("/ask", json={**ASK, "lang": "es"})
    assert r.status_code == 422 and "lang" in r.json()["error"] and seen == []


def test_busy_from_the_model_server_is_passed_on_as_429_with_the_retry_hint():
    with client(lambda req: httpx.Response(429, json={"error": "busy"}, headers={"Retry-After": "1"})) as c:
        r = c.post("/ask", json=ASK)
    assert r.status_code == 429 and r.headers["Retry-After"] == "1"


def test_too_slow_from_the_model_server_is_a_504():
    with client(lambda req: httpx.Response(504, json={"error": "waited past its time limit"})) as c:
        assert c.post("/ask", json=ASK).status_code == 504


def test_no_reply_within_the_time_limit_is_a_504():
    def slow(request):
        raise httpx.ReadTimeout("too slow", request=request)
    with client(slow) as c:
        assert c.post("/ask", json=ASK).status_code == 504


def test_a_model_server_that_cannot_be_reached_is_a_503():
    def down(request):
        raise httpx.ConnectError("refused", request=request)
    with client(down) as c:
        assert c.post("/ask", json=ASK).status_code == 503


def test_a_model_failure_is_a_502():
    with client(lambda req: httpx.Response(500, json={"error": "model failed: RuntimeError"})) as c:
        assert c.post("/ask", json=ASK).status_code == 502


def test_more_questions_at_once_than_the_limit_are_turned_away_without_calling_the_model():
    calls = []

    async def slow(request):
        calls.append(1)
        await asyncio.sleep(0.3)
        return httpx.Response(200, json={"output": "Not in the source.", "batch_size": 1, "waited_ms": 0, "ran_ms": 300})

    app = create_app("http://model", transport=httpx.MockTransport(slow), max_inflight=2)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            return await asyncio.gather(*[c.post("/ask", json=ASK) for _ in range(5)])

    codes = sorted(r.status_code for r in asyncio.run(run()))
    assert codes == [200, 200, 429, 429, 429] and len(calls) == 2


def test_health_is_green_when_the_expected_weights_are_loaded():
    with client(answering("x"), expected_adapter="abc123") as c:
        r = c.get("/health")
    assert r.status_code == 200 and r.json()["checks"]["model"]["ok"]


def test_health_is_red_when_other_weights_are_loaded():
    with client(answering("x"), expected_adapter="ffff00") as c:
        r = c.get("/health")
    assert r.status_code == 503
    assert "abc123" in r.json()["checks"]["model"]["error"]


def test_health_is_red_when_the_model_server_does_not_answer():
    def down(request):
        raise httpx.ConnectError("refused", request=request)
    with client(down) as c:
        assert c.get("/health").status_code == 503


def test_live_only_says_the_process_is_running():
    def down(request):
        raise httpx.ConnectError("refused", request=request)
    with client(down) as c:
        assert c.get("/live").status_code == 200


def test_metrics_count_requests_by_outcome_and_time_them():
    with client(answering("Not in the source.")) as c:
        c.post("/ask", json=ASK)
        c.post("/ask", json=ASK)
        c.post("/ask", json={**ASK, "lang": "es"})
        text = c.get("/metrics").text
    assert 'qa_requests_total{code="200"} 2' in text
    assert 'qa_requests_total{code="422"} 1' in text
    assert 'qa_answers_total{status="not_in_source"} 2' in text
    assert 'qa_request_seconds_bucket{le="+Inf"} 2' in text and "qa_request_seconds_sum" in text
    assert "qa_inflight 0" in text
