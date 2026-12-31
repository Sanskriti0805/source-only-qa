"""Build the second training file: the invented documents plus real, human-written passages.

    python -I real_train.py     -> out/train_v2.csv, out/train_real.jsonl, out/train_real_report.md

Real passages come from the training halves of the same three public sets used for the test
(SQuAD 2.0 train, GermanQuAD train, the PIAF passages not held out for testing). To keep the test
clean, a training passage is dropped when

- its Wikipedia article also appears in the test file (same title), or
- its text or its question appears in the test sources.

French has few passages left after that, so each French question is used twice where possible:
once with its answer sentence (answerable) and once with that sentence removed (unanswerable).
Italian has no human-written set, so Italian stays invented-documents only.
"""
import csv
import json
import random
import sys
import warnings
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import real_sets  # noqa: E402

REAL = real_sets.REAL
OUT = real_sets.OUT
SEED = 20261230
MAX_TOKENS = 900            # prompt + answer; longer examples are skipped so nothing gets cut off
TARGET = {                  # how many examples of each kind to keep, per set
    "squad_v2": {"answerable": 1000, "written_unanswerable": 700, "removed_unanswerable": 300},
    "germanquad": {"answerable": 1000, "removed_unanswerable": 1000},
    "piaf": {"answerable": 1000, "removed_unanswerable": 1000},
}


class Fixed:
    """Stands in for random.Random so make_example's coin flip is decided by the caller."""

    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


KEEP, REMOVE = Fixed(1.0), Fixed(0.0)


def norm_title(title):
    return " ".join(str(title).replace("_", " ").split()).lower()


def forms(row, lang, source, segmenter, title, body, want):
    """The examples one source row can give, for the kinds listed in `want`.

    Returns (examples, reason_if_none). A row with an answer can give an answerable example and,
    when its sentence can be removed cleanly, an unanswerable one.
    """
    out = []
    has_answer = len(row["answers"]["text"]) > 0
    if not has_answer:
        if "written_unanswerable" not in want:
            return [], "kind not wanted"
        ex, why = real_sets.make_example(row, lang, source, segmenter, title, body, KEEP, False)
        return ([ex], None) if ex else ([], why)
    if "answerable" in want:
        ex, why = real_sets.make_example(row, lang, source, segmenter, title, body, KEEP, False)
        if ex is None:
            return [], why
        out.append(ex)
    if "removed_unanswerable" in want:
        ex, why = real_sets.make_example(row, lang, source, segmenter, title, body, REMOVE, True)
        if ex is None:
            return out, why
        if ex["kind"] == "removed_unanswerable":
            out.append(ex)
    return out, None


def take(pool, targets, rng):
    """Up to targets[kind] examples of each kind, in a fixed shuffled order."""
    chosen = []
    for kind, n in sorted(targets.items()):
        items = [e for e in pool if e["kind"] == kind]
        rng.shuffle(items)
        chosen += items[:n]
    return chosen


def leaks(train, test_titles, test_contexts, test_questions, test_ids):
    """Reasons a training example may not be used, as a Counter. Empty when the file is clean."""
    bad = Counter()
    for e in train:
        if (e["source"], norm_title(e["_title"])) in test_titles:
            bad["article also in the test"] += 1
        if e["_context"] in test_contexts:
            bad["passage also in the test"] += 1
        if (e["lang"], e["_question"].lower()) in test_questions:
            bad["question also in the test"] += 1
        if e["id"] in test_ids:
            bad["id also in the test"] += 1
    return bad


def build():
    import pandas as pd
    import pysbd
    from transformers import AutoTokenizer

    warnings.filterwarnings("ignore", category=SyntaxWarning)
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(str(HERE / "models" / "Qwen3.5-2B"))
    held = set(json.loads((OUT / "piaf_test_contexts.json").read_text(encoding="utf-8")))
    test = [json.loads(l) for l in open(OUT / "real_test.jsonl", encoding="utf-8")]
    test_ids = {e["id"] for e in test}

    def rows_of(name):
        return pd.read_parquet(REAL / name).to_dict("records")

    # everything the test could have drawn from, by source
    squad_dev, german_test, piaf_all = rows_of("squad_v2/validation.parquet"), \
        rows_of("germanquad/test.parquet"), rows_of("piaf/train.parquet")
    piaf_test = [r for r in piaf_all if r["context"] in held]
    test_titles = {("squad_v2", norm_title(r["title"])) for r in squad_dev}
    test_titles |= {("germanquad", norm_title(real_sets.split_title(r["context"])[0])) for r in german_test}
    test_titles |= {("piaf", norm_title(r["title"])) for r in piaf_test}
    test_contexts = {r["context"] for r in squad_dev + german_test + piaf_test}
    test_questions = {(lang, " ".join(str(r["question"]).split()).lower())
                      for lang, rows in (("en", squad_dev), ("de", german_test), ("fr", piaf_test)) for r in rows}

    plan = [
        ("squad_v2", "en", rows_of("squad_v2/train.parquet")),
        ("germanquad", "de", rows_of("germanquad/train.parquet")),
        ("piaf", "fr", [r for r in piaf_all if r["context"] not in held]),
    ]
    chosen, skipped, available = [], Counter(), Counter()
    for source, lang, rows in plan:
        seg = pysbd.Segmenter(language=lang, clean=False, char_span=True)
        rng.shuffle(rows)
        want = set(TARGET[source])
        # enough rows to fill every target several times over; SQuAD train has 130,000
        budget = 12 * sum(TARGET[source].values())
        pool = []
        for r in rows[:budget]:
            if source == "germanquad":
                title, body, shift = real_sets.split_title(r["context"])
            else:
                title, body, shift = str(r["title"]).replace("_", " ").strip(), r["context"], 0
            if (source, norm_title(title)) in test_titles:
                skipped[(source, "article also in the test")] += 1
                continue
            r["_shift"] = shift
            made, why = forms(r, lang, source, seg, title, body, want)
            if why and not made:
                skipped[(source, why)] += 1
            for ex in made:
                if len(tok(ex["prompt"] + ex["gold"]).input_ids) > MAX_TOKENS:
                    skipped[(source, f"over {MAX_TOKENS} tokens")] += 1
                    continue
                ex["id"] = f"train-{ex['id']}-{ex['kind'][0]}"
                ex["split"] = "train_real"
                ex["_title"], ex["_context"] = title, r["context"]
                ex["_question"] = " ".join(str(r["question"]).split())
                pool.append(ex)
        for e in pool:
            available[(source, e["kind"])] += 1
        chosen += take(pool, TARGET[source], rng)

    bad = leaks(chosen, test_titles, test_contexts, test_questions, test_ids)
    if bad:
        raise RuntimeError(f"training file overlaps the test: {dict(bad)}")
    test_prompts = {e["prompt"] for e in test}
    if any(e["prompt"] in test_prompts for e in chosen):
        raise RuntimeError("a training prompt is identical to a test prompt")
    rng.shuffle(chosen)
    return chosen, skipped, available


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    chosen, skipped, available = build()
    public = [{k: v for k, v in e.items() if not k.startswith("_")} for e in chosen]
    with open(OUT / "train_real.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in public)

    with open(OUT / "train.csv", encoding="utf-8", newline="") as f:
        synthetic = list(csv.reader(f))[1:]
    rows = [(p, c) for p, c in synthetic] + [(e["prompt"], e["gold"]) for e in public]
    random.Random(SEED).shuffle(rows)
    with open(OUT / "train_v2.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows(rows)

    counts = Counter((e["source"], e["kind"]) for e in public)
    lines = ["# Second training file", "",
             f"{len(rows)} examples: {len(synthetic)} from invented documents (unchanged) and "
             f"{len(public)} from real passages.", "",
             "| Set | Kind | Kept | Available after filters |", "|---|---|---|---|"]
    lines += [f"| {s} | {k} | {n} | {available[(s, k)]} |" for (s, k), n in sorted(counts.items())]
    lines += ["", "## Source rows left out, and why", ""]
    lines += [f"- {s}: {why} ({n})" for (s, why), n in sorted(skipped.items())]
    lines += ["", "Checked: no training article, passage, question or prompt appears in the test file."]
    report = "\n".join(lines) + "\n"
    (OUT / "train_real_report.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
