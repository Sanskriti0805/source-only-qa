"""The API that callers use. Runs in the cluster; the model server is behind it.

    POST /ask {"lang": "en", "title": "...", "sentences": ["...", "..."], "question": "..."}
      200 {"status": "answer" | "not_in_source" | "unverified" | "unparsed",
           "sentence": 2, "quote": "...", "raw": "...", "ms": 412, "batch_size": 8}
      422 bad request (says why) | 429 busy, with Retry-After | 502 model failed
      503 model server unreachable | 504 too slow
    GET /health   the real path: is the model server answering, with the expected weights?
    GET /live     is this process running? (a different question)
    GET /metrics  Prometheus text

What it adds on top of the model:
- the request is checked, and the prompt is built in exactly the trained format;
- the reply is checked against the document before it is passed on (see answer.py);
- each copy takes a limited number of questions at once and turns the rest away at once,
  so a flood gets a quick "busy" instead of a slow timeout.
"""
import os
import time
from collections import Counter

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from serve.answer import BadRequest, check_request, interpret

BUCKETS = (0.25, 0.5, 1, 2, 4, 8, 16, 32)


def create_app(upstream, transport=None, max_inflight=64, timeout_s=20.0, expected_adapter=""):
    app = FastAPI(title="source-only-qa", docs_url=None, redoc_url=None, openapi_url=None)
    model = httpx.AsyncClient(base_url=upstream, transport=transport,
                              timeout=httpx.Timeout(timeout_s + 15, connect=3),
                              limits=httpx.Limits(max_connections=max_inflight + 8))
    codes, statuses, buckets = Counter(), Counter(), Counter()
    state = {"inflight": 0, "seconds": 0.0}

    def done(code, body, headers=None):
        codes[code] += 1
        return JSONResponse(body, status_code=code, headers=headers)

    @app.post("/ask")
    async def ask(request: Request):
        started = time.monotonic()
        try:
            body = await request.json()
            prompt = check_request(body)
        except BadRequest as e:
            return done(422, {"error": str(e)})
        except ValueError:
            return done(422, {"error": "the request must be JSON"})
        if state["inflight"] >= max_inflight:
            return done(429, {"error": "busy"}, {"Retry-After": "1"})
        state["inflight"] += 1
        try:
            r = await model.post("/generate", json={"prompt": prompt, "timeout_s": timeout_s})
        except httpx.TimeoutException:
            return done(504, {"error": "the model took too long"})
        except httpx.HTTPError:
            return done(503, {"error": "the model server cannot be reached"})
        finally:
            state["inflight"] -= 1
        if r.status_code == 429:
            return done(429, {"error": "busy"}, {"Retry-After": r.headers.get("Retry-After", "1")})
        if r.status_code == 504:
            return done(504, {"error": "the model took too long"})
        if r.status_code == 413:
            return done(422, {"error": r.json().get("error", "the request is too long")})
        if r.status_code != 200:
            return done(502, {"error": "the model failed"})
        out = r.json()
        result = interpret(out["output"], body["sentences"])
        took = time.monotonic() - started
        statuses[result["status"]] += 1
        state["seconds"] += took
        for le in BUCKETS:
            if took <= le:
                buckets[le] += 1
        return done(200, {**result, "raw": out["output"], "ms": round(took * 1000),
                          "batch_size": out.get("batch_size")})

    @app.get("/live")
    async def live():
        return {"ok": True}

    @app.get("/health")
    async def health():
        try:
            r = await model.get("/health", timeout=5)
            h = r.json() if r.status_code == 200 else {}
            if not h.get("ok"):
                check = {"ok": False, "error": f"model server answered {r.status_code}"}
            elif expected_adapter and h.get("adapter_sha256") != expected_adapter:
                check = {"ok": False, "error": f"wrong weights loaded: {h.get('adapter_sha256')}, "
                                               f"expected {expected_adapter}"}
            else:
                check = {"ok": True, "adapter_sha256": h.get("adapter_sha256"), "waiting": h.get("waiting")}
        except (httpx.HTTPError, ValueError) as e:
            check = {"ok": False, "error": f"no answer from the model server: {type(e).__name__}"}
        return JSONResponse({"ok": check["ok"], "checks": {"model": check}}, status_code=200 if check["ok"] else 503)

    @app.get("/metrics")
    async def metrics():
        lines = ["# TYPE qa_requests_total counter"]
        lines += [f'qa_requests_total{{code="{c}"}} {n}' for c, n in sorted(codes.items())]
        lines += ["# TYPE qa_answers_total counter"]
        lines += [f'qa_answers_total{{status="{s}"}} {n}' for s, n in sorted(statuses.items())]
        lines += ["# TYPE qa_request_seconds histogram"]
        lines += [f'qa_request_seconds_bucket{{le="{le}"}} {buckets[le]}' for le in BUCKETS]
        answered = sum(statuses.values())
        lines += [f'qa_request_seconds_bucket{{le="+Inf"}} {answered}', f"qa_request_seconds_sum {state['seconds']:.3f}",
                  f"qa_request_seconds_count {answered}", "# TYPE qa_inflight gauge", f"qa_inflight {state['inflight']}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


def from_env():
    return create_app(os.environ.get("MODEL_URL", "http://host.docker.internal:8077"),
                      max_inflight=int(os.environ.get("MAX_INFLIGHT", "64")),
                      timeout_s=float(os.environ.get("TIMEOUT_SECONDS", "20")),
                      expected_adapter=os.environ.get("EXPECTED_ADAPTER_SHA256", ""))
