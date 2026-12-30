"""Turn public, human-written question sets into the numbered-sentence format.

    python -I real_sets.py        -> out/real_test.jsonl, out/real_test_report.md

Sources (read as data only, from downloads/real/):
- SQuAD 2.0 validation, English. Passages from Wikipedia, questions written by crowd workers,
  including questions written on purpose to be unanswerable from the passage.
- GermanQuAD test, German. Wikipedia passages, questions written by people. No unanswerable ones.
- PIAF, French. Wikipedia passages, questions written by people. No unanswerable ones.

For German and French, half the questions are turned into unanswerable ones by removing the
sentence that holds the answer. That is only kept when the answer's text appears nowhere else in
the passage; otherwise the question stays answerable.
"""
import json
import random
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import qa  # noqa: E402

REAL = HERE / "downloads" / "real"
OUT = HERE / "out"
MAX_SENTENCES = 30          # longer passages are skipped, not cut
PER_LANGUAGE = 2000
SEED = 20261229
HEADING = re.compile(r"^\s*=+.*=+\s*$")


def sentence_spans(text, lang, segmenter):
    """[(start, end)] of sentences in `text`, skipping blank lines and '=== heading ===' lines.

    Offsets are positions in `text`, so an answer's character offset can be matched to a sentence.
    """
    spans, pos = [], 0
    for line in text.split("\n"):
        start = pos
        pos += len(line) + 1
        if not line.strip() or HEADING.match(line):
            continue
        offset = 0
        for seg in segmenter.segment(line):
            raw = seg.sent
            s = line.find(raw, offset)
            if s < 0:           # the splitter altered the text; fall back to the whole line
                spans = [sp for sp in spans if sp[0] < start]
                spans.append((start + (len(line) - len(line.lstrip())), start + len(line.rstrip())))
                break
            offset = s + len(raw)
            lead = len(raw) - len(raw.lstrip())
            a, b = start + s + lead, start + s + len(raw.rstrip())
            if b > a:
                spans.append((a, b))
    return spans


def locate(spans, answer_start, answer_text):
    """1-based index of the single sentence that fully contains the answer, or None."""
    end = answer_start + len(answer_text)
    for i, (a, b) in enumerate(spans, 1):
        if a <= answer_start and end <= b:
            return i
    return None


def make_example(row, lang, source, segmenter, title, body, rng, allow_removal):
    """One test example from a (passage, question, answers) row, or (None, reason)."""
    spans = sentence_spans(body, lang, segmenter)
    if not 2 <= len(spans) <= MAX_SENTENCES:
        return None, "passage too short or over 30 sentences"
    sentences = [body[a:b] for a, b in spans]
    if any("\n" in s for s in sentences):
        return None, "sentence contains a line break"
    texts = [str(t) for t in row["answers"]["text"]]
    starts = [int(s) for s in row["answers"]["answer_start"]]
    question = " ".join(str(row["question"]).split())
    base = {"id": f"{source}-{row['id']}", "source": source, "split": source, "lang": lang}

    if not texts:  # written to be unanswerable (SQuAD 2.0)
        return {**base, "kind": "written_unanswerable", "gold_index": None, "answer_texts": [],
                "prompt": qa.build_prompt(lang, title, sentences, question),
                "gold": qa.gold_completion(lang, sentences, None)}, None

    gold = locate(spans, starts[0] - row["_shift"], texts[0])
    if gold is None:
        return None, "answer not inside one sentence"
    if allow_removal and rng.random() < 0.5:
        rest = sentences[:gold - 1] + sentences[gold:]
        joined = " ".join(rest).lower()
        if len(rest) >= 2 and not any(t.strip().lower() in joined for t in texts if t.strip()):
            return {**base, "kind": "removed_unanswerable", "gold_index": None, "answer_texts": texts,
                    "prompt": qa.build_prompt(lang, title, rest, question),
                    "gold": qa.gold_completion(lang, rest, None)}, None
    return {**base, "kind": "answerable", "gold_index": gold, "answer_texts": sorted(set(texts)),
            "prompt": qa.build_prompt(lang, title, sentences, question),
            "gold": qa.gold_completion(lang, sentences, gold)}, None


def split_title(context):
    """GermanQuAD passages start with the page name on its own line."""
    first, _, rest = context.partition("\n")
    return first.replace("_", " ").strip(), rest, len(first) + 1


def build():
    import pandas as pd
    import pysbd

    warnings.filterwarnings("ignore", category=SyntaxWarning)
    rng = random.Random(SEED)
    examples, skipped, held_out = [], Counter(), {}
    plan = [
        ("squad_v2", "en", REAL / "squad_v2" / "validation.parquet", False),
        ("germanquad", "de", REAL / "germanquad" / "test.parquet", True),
        ("piaf", "fr", REAL / "piaf" / "train.parquet", True),
    ]
    for source, lang, path, allow_removal in plan:
        df = pd.read_parquet(path)
        seg = pysbd.Segmenter(language=lang, clean=False, char_span=True)
        rows = df.to_dict("records")
        if source == "piaf":
            # PIAF has no test split. Hold out whole passages, so none can be used for training later.
            contexts = sorted(set(r["context"] for r in rows))
            rng.shuffle(contexts)
            test_contexts = set(contexts[: len(contexts) * 6 // 10])
            held_out["piaf_test_passages"] = len(test_contexts)
            held_out["piaf_train_passages"] = len(contexts) - len(test_contexts)
            (OUT / "piaf_test_contexts.json").write_text(
                json.dumps(sorted(test_contexts), ensure_ascii=False), encoding="utf-8")
            rows = [r for r in rows if r["context"] in test_contexts]
        rng.shuffle(rows)
        made = []
        for r in rows:
            if source == "germanquad":
                title, body, shift = split_title(r["context"])
            else:
                title, body, shift = str(r["title"]).replace("_", " ").strip(), r["context"], 0
            r["_shift"] = shift
            ex, why = make_example(r, lang, source, seg, title, body, rng, allow_removal)
            if ex is None:
                skipped[(source, why)] += 1
            else:
                made.append(ex)
        # balance answerable / unanswerable, then cap
        yes = [e for e in made if e["gold_index"]]
        no = [e for e in made if not e["gold_index"]]
        n = min(len(yes), len(no), PER_LANGUAGE // 2)
        examples += yes[:n] + no[:n]
    return examples, skipped, held_out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    examples, skipped, held_out = build()
    with open(OUT / "real_test.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    counts = Counter((e["source"], e["kind"]) for e in examples)
    lines = ["# Real-document test file", "", f"{len(examples)} questions.", "",
             "| Set | Kind | Questions |", "|---|---|---|"]
    lines += [f"| {s} | {k} | {n} |" for (s, k), n in sorted(counts.items())]
    lines += ["", "## Questions left out, and why", ""]
    lines += [f"- {s}: {why} ({n})" for (s, why), n in sorted(skipped.items())]
    lines += ["", f"PIAF passages: {held_out}"]
    report = "\n".join(lines) + "\n"
    (OUT / "real_test_report.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
