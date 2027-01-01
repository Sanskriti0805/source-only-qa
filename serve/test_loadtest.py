"""The arithmetic behind the load-test table."""
from serve.loadtest import percentile, summarize


def test_percentile_uses_the_nearest_rank():
    values = [0.1 * i for i in range(1, 11)]          # 0.1 .. 1.0
    assert percentile(values, 50) == 0.5
    assert percentile(values, 95) == 1.0
    assert percentile([0.3], 99) == 0.3
    assert percentile([], 50) is None


def test_summary_counts_outcomes_and_times_only_the_answered_ones():
    samples = [(200, 0.2, True), (200, 0.4, True), (200, 0.6, False), (429, 0.01, None), (504, 20.0, None)]
    s = summarize(samples, seconds=10, users=5)
    assert s["users"] == 5 and s["sent"] == 5 and s["answered"] == 3
    assert s["answered_per_second"] == 0.3
    assert s["codes"] == {"200": 3, "429": 1, "504": 1}
    assert s["turned_away_percent"] == 20.0
    assert s["p50_s"] == 0.4 and s["p95_s"] == 0.6 and s["slowest_s"] == 0.6
    assert s["answers_changed"] == 1


def test_summary_of_a_run_where_nothing_was_answered():
    s = summarize([(503, 0.1, None)] * 4, seconds=2, users=2)
    assert s["answered"] == 0 and s["p50_s"] is None and s["answered_per_second"] == 0.0
