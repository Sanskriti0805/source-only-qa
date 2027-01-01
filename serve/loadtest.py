"""Load test: N people asking at once, each sending the next question as soon as the last returns.

    python -I serve/loadtest.py --users 10 50 200 --seconds 120 --out results/serve

Questions are the 1,264 invented-document test questions in a fixed shuffled order. Each reply
is compared with the answer the same model gave in the offline evaluation, so the table also
shows whether answers change under load. A person who is told "busy" waits the second the
service asks for and tries the next question.
"""
import argparse
import asyncio
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summarize(samples, seconds, users):
    """samples: (status code, seconds taken, same answer as offline? or None)."""
    times = [t for code, t, _ in samples if code == 200]
    codes = Counter(str(code) for code, _, _ in samples)
    rounded = lambda v: None if v is None else round(v, 3)
    return {
        "users": users, "seconds": seconds, "sent": len(samples), "answered": len(times),
        "answered_per_second": round(len(times) / seconds, 2),
        "codes": dict(sorted(codes.items())),
        "turned_away_percent": round(100 * codes.get("429", 0) / len(samples), 1) if samples else 0.0,
        "p50_s": rounded(percentile(times, 50)), "p95_s": rounded(percentile(times, 95)),
        "p99_s": rounded(percentile(times, 99)), "slowest_s": rounded(max(times, default=None)),
        "answers_changed": sum(1 for code, _, same in samples if code == 200 and same is False),
    }


async def run_level(url, users, seconds, questions, client_timeout):
    import httpx

    samples, position = [], iter(range(10 ** 9))
    stop_at = time.monotonic() + seconds

    async def person(client):
        while time.monotonic() < stop_at:
            request, expected = questions[next(position) % len(questions)]
            started = time.monotonic()
            try:
                r = await client.post(url + "/ask", json=request)
                code = r.status_code
                same = (r.json()["raw"].strip() == expected) if code == 200 else None
            except httpx.TimeoutException:
                code, same = 598, None            # the client gave up waiting
            except httpx.HTTPError:
                code, same = 599, None            # no connection
            samples.append((code, time.monotonic() - started, same))
            if code == 429:
                await asyncio.sleep(1)

    limits = httpx.Limits(max_connections=users + 10, max_keepalive_connections=users + 10)
    async with httpx.AsyncClient(timeout=client_timeout, limits=limits) as client:
        await asyncio.gather(*[person(client) for _ in range(users)])
    return samples


def model_counters(model_url):
    import requests
    try:
        return requests.get(model_url + "/health", timeout=5).json()
    except (requests.RequestException, ValueError):
        return {}


def main():
    from serve.canary import load, parse_prompt

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model-url", default="http://127.0.0.1:8077")
    ap.add_argument("--users", type=int, nargs="+", default=[10, 50, 200])
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--client-timeout", type=float, default=60)
    ap.add_argument("--out", default=str(HERE.parent / "results" / "serve"))
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    out = HERE.parent / "out"
    expected = {r["id"]: r["output"].strip() for r in load(out / "answers_tuned.jsonl")}
    examples = sorted(load(out / "test.jsonl"), key=lambda e: e["id"])
    random.Random(20261231).shuffle(examples)
    questions = [(parse_prompt(e["lang"], e["prompt"]), expected[e["id"]]) for e in examples]
    Path(args.out).mkdir(parents=True, exist_ok=True)

    for users in args.users:
        before = model_counters(args.model_url)
        started = time.time()
        samples = asyncio.run(run_level(args.url, users, args.seconds, questions, args.client_timeout))
        elapsed = time.time() - started
        after = model_counters(args.model_url)
        summary = summarize(samples, round(elapsed, 1), users)
        batches = after.get("batches", 0) - before.get("batches", 0)
        if batches:
            summary["mean_batch_size"] = round((after["answered"] - before["answered"]) / batches, 1)
        summary["started"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
        name = f"load_{args.label + '_' if args.label else ''}{users}.json"
        (Path(args.out) / name).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)
        time.sleep(5)                              # let the waiting line drain before the next level


if __name__ == "__main__":
    main()
