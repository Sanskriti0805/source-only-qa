"""The hourly check: fixed questions, fixed expected answers, alarm on any change."""
import qa
from serve.canary import judge, parse_prompt, pick

DOC = ["The rent is EUR 900.", "The tenant is Ana Keller."]


def example(i, lang="en"):
    return {"id": f"q{i}", "lang": lang, "prompt": qa.build_prompt(lang, f"Lease {i}", DOC, f"Question {i}?")}


def test_a_prompt_is_taken_apart_into_the_request_that_rebuilds_it():
    for lang in qa.LANGS:
        prompt = qa.build_prompt(lang, "Lease (ref. D1)", DOC, "Who is the tenant?")
        assert parse_prompt(lang, prompt) == {"lang": lang, "title": "Lease (ref. D1)", "sentences": DOC,
                                              "question": "Who is the tenant?"}


def test_pick_takes_questions_the_untrained_model_answers_differently_first():
    examples = [example(i) for i in range(20)]
    tuned = {e["id"]: "[1] The rent is EUR 900." for e in examples}
    base = dict(tuned)
    for i in (3, 7, 11):
        base[f"q{i}"] = "Not in the source."
    rows = pick(examples, base, tuned, sensitive=2, steady=4, seed=1)
    kinds = [r["kind"] for r in rows]
    assert kinds.count("sensitive") == 2 and kinds.count("steady") == 4
    assert {r["id"] for r in rows if r["kind"] == "sensitive"} <= {"q3", "q7", "q11"}
    assert all(r["expected"] == tuned[r["id"]] and r["request"]["sentences"] == DOC for r in rows)
    assert len({r["id"] for r in rows}) == 6


def test_pick_is_the_same_every_time_for_one_seed():
    examples = [example(i) for i in range(30)]
    tuned = {e["id"]: "x" for e in examples}
    base = {e["id"]: ("y" if int(e["id"][1:]) % 2 else "x") for e in examples}
    assert pick(examples, base, tuned, 5, 5, seed=7) == pick(examples, base, tuned, 5, 5, seed=7)


def test_pick_spreads_the_sensitive_questions_over_the_languages():
    examples = [example(i, lang) for i, lang in enumerate(qa.LANGS * 10)]
    tuned = {e["id"]: "x" for e in examples}
    base = {e["id"]: "y" for e in examples}
    rows = pick(examples, base, tuned, sensitive=8, steady=0, seed=3)
    assert sorted(r["request"]["lang"] for r in rows) == sorted(qa.LANGS * 2)


ROWS = [{"id": "a", "expected": "[1] The rent is EUR 900."}, {"id": "b", "expected": "Not in the source."}]


def test_identical_answers_are_healthy():
    v = judge(ROWS, {"a": "[1] The rent is EUR 900.\n", "b": "Not in the source."})
    assert v["ok"] and v["changed"] == [] and v["unanswered"] == [] and v["asked"] == 2


def test_one_changed_answer_raises_the_alarm_and_names_the_question():
    v = judge(ROWS, {"a": "[1] The rent is EUR 900.", "b": "[2] The tenant is Ana Keller."})
    assert not v["ok"] and v["changed"] == ["b"]


def test_changes_up_to_the_allowed_number_are_tolerated():
    v = judge(ROWS, {"a": "[1] The rent is EUR 900.", "b": "[2] The tenant is Ana Keller."}, max_changed=1)
    assert v["ok"] and v["changed"] == ["b"]


def test_a_question_that_got_no_answer_raises_the_alarm_whatever_is_allowed():
    v = judge(ROWS, {"a": "[1] The rent is EUR 900.", "b": None}, max_changed=5)
    assert not v["ok"] and v["unanswered"] == ["b"]


# ---- the every-minute health check ----

from serve.canary import health_verdict


def test_a_healthy_reply_is_ok():
    assert health_verdict(200, {"ok": True, "checks": {"model": {"ok": True}}}) == (True, "")


def test_an_unhealthy_reply_names_the_failed_check():
    ok, detail = health_verdict(503, {"ok": False, "checks": {"model": {"ok": False, "error": "wrong weights loaded"}}})
    assert not ok and "wrong weights loaded" in detail


def test_no_reply_at_all_is_unhealthy():
    ok, detail = health_verdict(None, None)
    assert not ok and "no answer" in detail


# ---- the whole job, against a stand-in service ----

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from serve import canary


@pytest.fixture
def service(monkeypatch):
    """A stand-in for the API: answers every question with `reply(question)`, health with `health`."""
    state = {"reply": lambda request: "x", "health": (200, {"ok": True, "checks": {}})}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(*state["health"])

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send(200, {"raw": state["reply"](request)})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GATEWAY_URL", f"http://127.0.0.1:{server.server_address[1]}")
    yield state
    server.shutdown()


def expected_by_question():
    return {r["request"]["title"] + r["request"]["question"]: r["expected"] for r in canary.load(canary.SET)}


def test_the_job_passes_when_every_answer_is_the_recorded_one(service, capsys):
    known = expected_by_question()
    service["reply"] = lambda q: known[q["title"] + q["question"]]
    assert canary.main([]) == 0
    assert json.loads(capsys.readouterr().out)["event"] == "ok"


def test_the_job_fails_with_an_alert_when_answers_change(service, capsys):
    service["reply"] = lambda q: "Not in the source."
    assert canary.main([]) == 1
    line = json.loads(capsys.readouterr().out)
    assert line["event"] == "ALERT" and line["check"] == "answers" and line["changed"] > 0


def test_the_health_job_passes_on_green_and_alerts_on_red(service, capsys):
    assert canary.main(["--health"]) == 0
    service["health"] = (503, {"ok": False, "checks": {"model": {"ok": False, "error": "wrong weights loaded"}}})
    assert canary.main(["--health"]) == 1
    assert "wrong weights loaded" in capsys.readouterr().out


# ---- keeping only questions whose answer does not depend on the batch they land in ----

from serve.canary import settle


def test_settle_keeps_questions_answered_the_same_in_every_round_and_records_that_answer():
    rows = [{"id": i, "kind": "sensitive" if i < 3 else "steady", "expected": "old"} for i in range(6)]
    rounds = [{i: "A" for i in range(6)}, {i: "A " for i in range(6)}]
    rounds[1][1] = "B"                      # question 1 flips between rounds
    rounds[0][4] = None                     # question 4 got no answer once
    kept = settle(rows, rounds, sensitive=2, steady=2)
    assert [r["id"] for r in kept] == [0, 2, 3, 5]
    assert all(r["expected"] == "A" for r in kept)


def test_settle_refuses_to_return_a_short_set():
    rows = [{"id": 0, "kind": "sensitive", "expected": "x"}]
    with pytest.raises(RuntimeError, match="stable"):
        settle(rows, [{0: "A"}, {0: "B"}], sensitive=1, steady=0)
