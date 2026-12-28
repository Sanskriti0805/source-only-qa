"""Run a model over out/test.jsonl and save its answers.

    python -I evaluate.py --model models/Qwen3.5-2B --out out/answers_base.jsonl
    python -I evaluate.py --model models/Qwen3.5-2B --adapter models/adapter --out out/answers_tuned.jsonl

Both runs use the same prompts, the same chat template, greedy decoding and thinking switched off.
The only difference is the LoRA adapter. Model folders are read as data: no remote code is run.
Re-running continues from where an interrupted run stopped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def load_model(model_dir, adapter_dir):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kwargs = dict(dtype=torch.bfloat16, trust_remote_code=False, use_safetensors=True)
    # Load the full model class. The adapter was trained on it, and its weights are named
    # model.language_model.layers.*; the text-only class names them model.layers.* and PEFT then
    # skips every adapter tensor with only a warning. That happened on the first attempt.
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(model_dir, **kwargs)
    loader = type(model).__name__
    if adapter_dir:
        import warnings
        from peft import PeftModel
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = PeftModel.from_pretrained(model, adapter_dir)
        bad = [str(w.message)[:300] for w in caught
               if "missing adapter keys" in str(w.message) or "unexpected" in str(w.message).lower()]
        if bad:
            raise RuntimeError("adapter did not load cleanly: " + " | ".join(bad))
        lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
        live = sum(1 for p in lora_b if float(p.abs().sum()) > 0)
        if not lora_b or live != len(lora_b):
            raise RuntimeError(f"adapter looks inactive: {live} of {len(lora_b)} LoRA matrices are non-zero")
        loader += f" + LoRA adapter ({len(lora_b)} matrices, all non-zero)"
        model = model.merge_and_unload()
    model.to("cuda").eval()
    return tok, model, loader


def chat_text(tok, prompt):
    messages = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--test", default=str(HERE / "out" / "test.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    import torch

    examples = [json.loads(l) for l in open(args.test, encoding="utf-8")]
    if args.limit:
        examples = examples[:: max(1, len(examples) // args.limit)][: args.limit]
    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()}
    todo = [e for e in examples if e["id"] not in done]
    print(f"{len(examples)} examples, {len(done)} already answered, {len(todo)} to run", flush=True)
    if not todo:
        return

    tok, model, loader = load_model(args.model, args.adapter)
    print(f"loaded with {loader}; adapter: {args.adapter or 'none'}; "
          f"GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    print("--- prompt as the model sees it (first example) ---", flush=True)
    print(chat_text(tok, todo[0]["prompt"])[-700:], flush=True)
    print("---", flush=True)

    todo.sort(key=lambda e: len(e["prompt"]))
    start = time.time()
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            texts = [chat_text(tok, e["prompt"]) for e in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for e, ids in zip(batch, new):
                text = tok.decode(ids, skip_special_tokens=True)
                f.write(json.dumps({"id": e["id"], "output": text}, ensure_ascii=False) + "\n")
            f.flush()
            n = i + len(batch)
            if (i // args.batch_size) % 10 == 0 or n == len(todo):
                rate = n / (time.time() - start)
                print(f"{n}/{len(todo)}  {rate:.1f} examples/s  "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
