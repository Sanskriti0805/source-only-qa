"""The batcher groups questions that arrive close together into one GPU call."""
import threading
import time

import pytest

from serve.batcher import Batcher, Expired, Full


def echo(prompts):
    return [p.upper() for p in prompts]


def make(run=echo, **kw):
    kw.setdefault("max_wait", 0.05)
    return Batcher(run, **kw)


def test_one_question_gets_its_own_answer():
    b = make()
    b.start()
    try:
        assert b.submit("abc").result(timeout=2).output == "ABC"
    finally:
        b.stop()


def test_questions_waiting_together_run_as_one_batch():
    sizes = []
    b = make(lambda ps: (sizes.append(len(ps)), echo(ps))[1], max_batch=8)
    futures = [b.submit(f"q{i}") for i in range(5)]   # queued before the worker starts
    b.start()
    try:
        assert [f.result(timeout=2).output for f in futures] == [f"Q{i}" for i in range(5)]
        assert sizes == [5]
    finally:
        b.stop()


def test_a_batch_never_exceeds_the_limit():
    sizes = []
    b = make(lambda ps: (sizes.append(len(ps)), echo(ps))[1], max_batch=4)
    futures = [b.submit(f"q{i}") for i in range(10)]
    b.start()
    try:
        for f in futures:
            f.result(timeout=2)
        assert max(sizes) == 4 and sum(sizes) == 10
    finally:
        b.stop()


def test_each_caller_gets_the_answer_to_its_own_question():
    b = make(max_batch=8)
    b.start()
    got = {}

    def ask(i):
        got[i] = b.submit(f"question-{i}").result(timeout=5).output

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(40)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert got == {i: f"QUESTION-{i}" for i in range(40)}
    finally:
        b.stop()


def test_a_full_queue_turns_new_questions_away():
    b = make(max_queue=3)            # worker not started, so nothing drains
    for i in range(3):
        b.submit(f"q{i}")
    with pytest.raises(Full):
        b.submit("one too many")


def test_a_question_past_its_deadline_is_not_sent_to_the_gpu():
    seen = []
    b = make(lambda ps: (seen.extend(ps), echo(ps))[1])
    late = b.submit("late", deadline=time.monotonic() - 1)
    fresh = b.submit("fresh", deadline=time.monotonic() + 30)
    b.start()
    try:
        assert fresh.result(timeout=2).output == "FRESH"
        with pytest.raises(Expired):
            late.result(timeout=2)
        assert seen == ["fresh"]
    finally:
        b.stop()


def test_a_failed_batch_fails_its_questions_and_the_next_batch_still_runs():
    calls = []

    def flaky(ps):
        calls.append(list(ps))
        if len(calls) == 1:
            raise RuntimeError("GPU hiccup")
        return echo(ps)

    b = make(flaky, max_batch=2)
    first = [b.submit("a"), b.submit("b")]
    b.start()
    try:
        for f in first:
            with pytest.raises(RuntimeError, match="GPU hiccup"):
                f.result(timeout=2)
        assert b.submit("c").result(timeout=2).output == "C"
    finally:
        b.stop()


def test_an_answer_reports_its_batch_size_and_timings():
    b = make(max_batch=8)
    futures = [b.submit("x"), b.submit("y"), b.submit("z")]
    b.start()
    try:
        r = futures[0].result(timeout=2)
        assert r.batch_size == 3 and r.waited_s >= 0 and r.ran_s >= 0
    finally:
        b.stop()


def test_stats_count_what_happened():
    b = make(max_queue=2)
    b.submit("a")
    b.submit("b")
    with pytest.raises(Full):
        b.submit("c")
    assert b.stats()["waiting"] == 2 and b.stats()["turned_away"] == 1
    b.start()
    try:
        deadline = time.monotonic() + 2
        while b.stats()["answered"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        s = b.stats()
        assert s["answered"] == 2 and s["batches"] == 1 and s["waiting"] == 0
    finally:
        b.stop()
