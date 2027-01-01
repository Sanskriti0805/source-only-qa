"""The hourly quality check. Runs as its own job, apart from the service it checks.

It asks the service a fixed set of questions and compares each reply with the answer recorded
when the service was known to be good. The model answers with greedy decoding, so the same
question should get the same answer every time. If answers change, something underneath changed:
the wrong weights, weights that did not load, a different prompt format.

A health check cannot see that. On this project's first attempt the trained weights silently
failed to load and every "is it up?" signal was green; only the answers showed it.

    python -m serve.canary                 # ask, compare, exit 1 and print ALERT if it fails
    python -m serve.canary --health        # the every-minute check: is /health green?
    python -m serve.canary --build         # choose the questions (needs out/ and the model server running)
    python -m serve.canary --record        # re-record expected answers from a service known to be good

Half the questions are ones the untrained model answers differently from the trained one, so
"the weights are not applied" changes many answers at once. The other half are a plain sample.
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import qa

HERE = Path(__file__).parent
SET = HERE / "canary.jsonl"


def parse_prompt(lang, prompt):
    """Undo qa.build_prompt: instruction, blank line, title, numbered sentences, blank line, question."""
    _, body, last = prompt.split("\n\n")
    title, *lines = body.split("\n")
    sentences = [qa.MARKER.match(line).group(2) for line in lines]
    return {"lang": lang, "title": title, "sentences": sentences,
            "question": last[len(qa.QUESTION_LABEL[lang]) + 1:]}


def pick(examples, base, tuned, sensitive, steady, seed):
    rng = random.Random(seed)
    pool = sorted(examples, key=lambda e: e["id"])
    rng.shuffle(pool)
    differs = [e for e in pool if base[e["id"]].strip() != tuned[e["id"]].strip()]
    chosen, by_lang = [], {lang: [e for e in differs if e["lang"] == lang] for lang in qa.LANGS}
    while len(chosen) < sensitive and any(by_lang.values()):      # one language at a time, in turn
        for lang in qa.LANGS:
            if by_lang[lang] and len(chosen) < sensitive:
                chosen.append((by_lang[lang].pop(0), "sensitive"))
    taken = {e["id"] for e, _ in chosen}
    chosen += [(e, "steady") for e in [e for e in pool if e["id"] not in taken][:steady]]
    return [{"id": e["id"], "kind": kind, "request": parse_prompt(e["lang"], e["prompt"]),
             "expected": tuned[e["id"]].strip()} for e, kind in chosen]


def judge(rows, replies, max_changed=0):
    """replies: question id -> the service's raw answer, or None if it gave none."""
    unanswered = [r["id"] for r in rows if replies.get(r["id"]) is None]
    changed = [r["id"] for r in rows if replies.get(r["id"]) is not None
               and replies[r["id"]].strip() != r["expected"]]
    return {"ok": not unanswered and len(changed) <= max_changed, "asked": len(rows),
            "changed": changed, "unanswered": unanswered}


def settle(rows, rounds, sensitive, steady):
    """Keep the questions answered identically in every round; that answer becomes the expected one.

    rounds: list of {question id: answer or None}, one per way of batching the questions.
    One answer in sixty or so depends on which other questions share its batch (see the README).
    A check with zero tolerance can only use questions that do not.
    """
    kept, room = [], {"sensitive": sensitive, "steady": steady}
    for r in rows:
        answers = {(a.strip() if a is not None else None) for a in (rnd.get(r["id"]) for rnd in rounds)}
        if len(answers) == 1 and None not in answers and room[r["kind"]] > 0:
            room[r["kind"]] -= 1
            kept.append({**r, "expected": answers.pop()})
    if any(room.values()):
        raise RuntimeError(f"not enough stable questions: still need {room}")
    return kept


def health_verdict(code, body):
    """The every-minute check: (healthy?, what is wrong) from the service's /health reply."""
    if code is None:
        return False, "no answer from the service"
    if code == 200 and isinstance(body, dict) and body.get("ok"):
        return True, ""
    checks = body.get("checks", {}) if isinstance(body, dict) else {}
    bad = {k: v.get("error", "failed") for k, v in checks.items() if not v.get("ok")}
    return False, json.dumps(bad or {"http": code}, ensure_ascii=False)[:400]


def emit(event, **fields):
    print(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "epoch": round(time.time(), 2),
                      "logger": "canary", "event": event, **fields}, ensure_ascii=False), flush=True)


def alert(detail):
    emit("ALERT", **detail)
    hook = os.environ.get("ALERT_WEBHOOK_URL", "")
    if hook:
        import requests
        try:
            requests.post(hook, json={"text": f"source-only-qa ALERT: {json.dumps(detail)}"}, timeout=5)
        except requests.RequestException as e:
            emit("webhook_failed", error=type(e).__name__)


def ask_all(rows, url, workers=8, timeout=60):
    import requests

    def one(row):
        try:
            r = requests.post(url + "/ask", json=row["request"], timeout=timeout)
            return row["id"], (r.json()["raw"] if r.status_code == 200 else None)
        except (requests.RequestException, ValueError, KeyError):
            return row["id"], None

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, rows))


def ask_model(rows, model_url, workers):
    """Ask the model server directly, `workers` questions at a time (1 = each alone in its batch)."""
    import requests

    def one(row):
        try:
            r = requests.post(model_url + "/generate", json={"prompt": qa.build_prompt(**row["request"])}, timeout=120)
            return row["id"], (r.json()["output"] if r.status_code == 200 else None)
        except (requests.RequestException, ValueError, KeyError):
            return row["id"], None

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, rows))


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def save(rows):
    SET.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def main(argv):
    out = HERE.parent / "out"
    if "--build" in argv:
        answers = lambda name: {r["id"]: r["output"] for r in load(out / name)}
        rows = pick(load(out / "test.jsonl"), answers("answers_base.jsonl"), answers("answers_tuned.jsonl"),
                    sensitive=45, steady=45, seed=20261231)
        model_url = os.environ.get("MODEL_URL", "http://127.0.0.1:8077")
        rounds = [ask_model(rows, model_url, 1), ask_model(rows, model_url, len(rows)),
                  ask_model(list(reversed(rows)), model_url, 7)]
        offline = sum(any(rnd[r["id"]] is None or rnd[r["id"]].strip() != r["expected"] for rnd in rounds) for r in rows)
        kept = settle(rows, rounds, sensitive=30, steady=30)
        save(kept)
        print(f"asked {len(rows)} candidates three ways; {offline} did not match the offline answer every time; "
              f"wrote {len(kept)} stable questions to {SET}")
        return 0
    url = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8090")
    if "--health" in argv:
        import requests
        try:
            r = requests.get(url + "/health", timeout=10)
            ok, detail = health_verdict(r.status_code, r.json())
        except (requests.RequestException, ValueError):
            ok, detail = health_verdict(None, None)
        if ok:
            emit("healthy")
            return 0
        alert({"check": "health", "detail": detail})
        return 1
    rows = load(SET)
    started = time.time()
    replies = ask_all(rows, url)
    if "--record" in argv:
        if any(v is None for v in replies.values()):
            print(f"not recorded: {sum(v is None for v in replies.values())} questions got no answer")
            return 1
        moved = sum(replies[r["id"]].strip() != r["expected"] for r in rows)
        for r in rows:
            r["expected"] = replies[r["id"]].strip()
        save(rows)
        print(f"recorded {len(rows)} answers; {moved} differ from what was there")
        return 0
    verdict = judge(rows, replies, int(os.environ.get("CANARY_MAX_CHANGED", "0")))
    detail = dict(asked=verdict["asked"], changed=len(verdict["changed"]), unanswered=len(verdict["unanswered"]),
                  seconds=round(time.time() - started, 1), examples=(verdict["changed"] + verdict["unanswered"])[:5])
    if verdict["ok"]:
        emit("ok", **detail)
        return 0
    alert({"check": "answers", **detail})
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
