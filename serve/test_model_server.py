"""The model server's HTTP face, with a stand-in for the model (no GPU needed)."""
import threading
import time

import pytest
import requests

from serve.model_server import make_server


def echo(prompts):
    return [p.upper() for p in prompts]


@pytest.fixture
def serve():
    running = []

    def start(run=echo, **kw):
        kw.setdefault("max_wait", 0.02)
        server, batcher = make_server(run, {"adapter_sha256": "abc123", "loader": "stand-in"}, "127.0.0.1", 0, **kw)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        running.append((server, batcher))
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server, batcher in running:
        server.shutdown()
        batcher.stop()


def test_generate_returns_the_models_answer(serve):
    r = requests.post(serve() + "/generate", json={"prompt": "abc"}, timeout=5)
    assert r.status_code == 200
    assert r.json()["output"] == "ABC" and r.json()["batch_size"] == 1


def test_questions_sent_at_the_same_moment_share_a_batch(serve):
    url = serve(lambda ps: (time.sleep(0.05), echo(ps))[1], max_wait=0.2, max_batch=8)
    sizes = []

    def ask(i):
        sizes.append(requests.post(url + "/generate", json={"prompt": f"q{i}"}, timeout=5).json()["batch_size"])

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(sizes) > 1


def test_a_full_waiting_line_answers_busy_with_a_retry_hint(serve):
    release = threading.Event()
    url = serve(lambda ps: (release.wait(5), echo(ps))[1], max_batch=1, max_queue=1)
    codes = []

    def ask():
        codes.append(requests.post(url + "/generate", json={"prompt": "x"}, timeout=10))

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    busy = requests.post(url + "/generate", json={"prompt": "x"}, timeout=5)
    release.set()
    for t in threads:
        t.join()
    assert busy.status_code == 429 and busy.headers["Retry-After"] == "1"
    assert 200 in {r.status_code for r in codes}


def test_a_question_that_waits_past_its_time_limit_gets_504(serve):
    url = serve(lambda ps: (time.sleep(0.6), echo(ps))[1], max_batch=1)
    slow = threading.Thread(target=lambda: requests.post(url + "/generate", json={"prompt": "first"}, timeout=5))
    slow.start()
    time.sleep(0.1)
    r = requests.post(url + "/generate", json={"prompt": "second", "timeout_s": 0.2}, timeout=5)
    slow.join()
    assert r.status_code == 504


def test_a_model_failure_is_a_500_and_the_server_keeps_answering(serve):
    calls = []

    def flaky(ps):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return echo(ps)

    url = serve(flaky)
    assert requests.post(url + "/generate", json={"prompt": "a"}, timeout=5).status_code == 500
    assert requests.post(url + "/generate", json={"prompt": "b"}, timeout=5).json()["output"] == "B"


@pytest.mark.parametrize("body", ["not json", "{}", '{"prompt": ""}', '{"prompt": 5}', "[1]"])
def test_a_malformed_request_is_a_400(serve, body):
    r = requests.post(serve() + "/generate", data=body, headers={"Content-Type": "application/json"}, timeout=5)
    assert r.status_code == 400


def test_a_prompt_the_model_cannot_take_is_a_413(serve):
    url = serve(reject=lambda p: "prompt is 2000 tokens; the limit is 1200" if len(p) > 10 else None)
    r = requests.post(url + "/generate", json={"prompt": "x" * 11}, timeout=5)
    assert r.status_code == 413 and "limit" in r.json()["error"]


def test_health_reports_which_weights_are_loaded_and_the_counters(serve):
    url = serve()
    requests.post(url + "/generate", json={"prompt": "a"}, timeout=5)
    h = requests.get(url + "/health", timeout=5).json()
    assert h["ok"] and h["adapter_sha256"] == "abc123" and h["answered"] == 1 and h["waiting"] == 0


def test_an_unknown_path_is_a_404(serve):
    assert requests.get(serve() + "/nope", timeout=5).status_code == 404
