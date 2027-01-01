"""The model, on the laptop's graphics card, behind a small HTTP server.

    python -I serve/model_server.py --model models/Qwen3.5-2B --adapter models/adapter

It runs outside the cluster because that is where the graphics card is. It listens on this
machine only (127.0.0.1); the cluster reaches it through Docker's host address. Only the
standard library is used here, so the environment that holds the model needs nothing new.

    POST /generate {"prompt": "...", "timeout_s": 20}  -> {"output", "batch_size", "waited_ms", "ran_ms"}
         429 busy (waiting line full) | 504 waited past its limit | 413 too long | 500 model failed
    GET  /health  -> which weights are loaded, and the counters
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from serve.batcher import Batcher, Expired, Full  # noqa: E402

DEFAULT_TIMEOUT, LONGEST_TIMEOUT = 30.0, 120.0


def make_server(run_batch, info, host, port, reject=None, **batcher_kw):
    batcher = Batcher(run_batch, **batcher_kw)
    batcher.start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):          # one line per request would drown the useful output
            pass

        def reply(self, code, body, headers=()):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"ok": True, **info, **batcher.stats()})
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path != "/generate":
                return self.reply(404, {"error": "not found"})
            try:
                body = json.loads(raw)
                prompt = body["prompt"]
                limit = min(float(body.get("timeout_s", DEFAULT_TIMEOUT)), LONGEST_TIMEOUT)
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self.reply(400, {"error": 'send {"prompt": "...", "timeout_s": 20}'})
            problem = reject(prompt) if reject else None
            if problem:
                return self.reply(413, {"error": problem})
            try:
                future = batcher.submit(prompt, deadline=time.monotonic() + limit)
            except Full:
                return self.reply(429, {"error": "busy"}, [("Retry-After", "1")])
            try:
                # The deadline covers waiting in line. A batch that has started is allowed to finish.
                a = future.result(timeout=limit + LONGEST_TIMEOUT)
            except (Expired, FutureTimeout):
                return self.reply(504, {"error": "waited past its time limit"})
            except Exception as e:
                return self.reply(500, {"error": f"model failed: {type(e).__name__}"})
            self.reply(200, {"output": a.output, "batch_size": a.batch_size,
                             "waited_ms": round(a.waited_s * 1000), "ran_ms": round(a.ran_s * 1000)})

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 512

    return Server((host, port), Handler), batcher


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--max-wait-ms", type=int, default=30)
    ap.add_argument("--max-queue", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--max-prompt-tokens", type=int, default=1200)
    ap.add_argument("--drill-report-adapter", metavar="DIR",
                    help="alarm drill only: load NO adapter but report this one's fingerprint. Reproduces "
                         "this project's first attempt, where the weights silently did not load.")
    args = ap.parse_args()

    import torch
    from evaluate import chat_text, load_model

    tok, model, loader = load_model(args.model, args.adapter)

    def run_batch(prompts):
        enc = tok([chat_text(tok, p) for p in prompts], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        return [tok.decode(ids, skip_special_tokens=True) for ids in gen[:, enc["input_ids"].shape[1]:]]

    def reject(prompt):
        n = len(tok(chat_text(tok, prompt)).input_ids)
        return f"prompt is {n} tokens; the limit is {args.max_prompt_tokens}" if n > args.max_prompt_tokens else None

    claimed = args.drill_report_adapter or args.adapter
    adapter_file = Path(claimed) / "adapter_model.safetensors" if claimed else None
    if args.drill_report_adapter:
        loader += " [DRILL: reporting an adapter that is not loaded]"
    info = {"loader": loader, "adapter_sha256": sha256(adapter_file) if adapter_file else "none",
            "max_batch": args.max_batch, "max_queue": args.max_queue}
    run_batch(["warm-up"])                          # first call is slow; do it before taking traffic
    server, _ = make_server(run_batch, info, "127.0.0.1", args.port, reject=reject, max_batch=args.max_batch,
                            max_wait=args.max_wait_ms / 1000, max_queue=args.max_queue)
    print(f"ready on 127.0.0.1:{args.port}; {loader}; adapter sha256 {info['adapter_sha256'][:12]}; "
          f"GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
