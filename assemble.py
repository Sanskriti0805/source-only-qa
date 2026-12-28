"""Check the translated documents against their English source and build the final files.

    python assemble.py out/pilot_translated.json              -> report only
    python -I assemble.py downloads/translated/source_only_docs_translated.jsonl --write
                                                  -> out/train.csv, out/test.jsonl, out/verify_report.md

Input: Adaption's Download file (.jsonl), or JSON copied from its View tab. Each row has the
document, its questions, and a language code: "original", "de", "fr" or "it".
Downloaded files are read as data only; run with `python -I`.
A translated document is used only if every check in qa.verify_translation passes.
Completions are never taken from the translation: they are rebuilt here from the
translated document, so the quoted sentence always matches it character for character.
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # so `python -I assemble.py` still finds qa.py
import qa  # noqa: E402

OUT = Path(__file__).parent / "out"
DOC_ID = re.compile(r"D\d{4}")


def load_docs():
    with open(OUT / "docs.jsonl", encoding="utf-8") as f:
        return {d["doc_id"]: d for d in map(json.loads, f)}


def load_rows(path):
    """Rows as {prompt, completion, lang} from either export format.

    .json  : list copied from the View tab, already in that shape
    .jsonl : Adaption's Download file, one object per line with target_language_code
    """
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
        return [{"prompt": str(r["prompt"]), "completion": str(r["completion"]),
                 "lang": str(r["target_language_code"])} for r in raw]
    return json.loads(text)


def check_rows(rows, docs):
    """Return (accepted, failures). accepted[(doc_id, lang)] = (title, sentences, questions)."""
    accepted, failures = {}, []
    for row in rows:
        lang = row["lang"]
        ids = DOC_ID.findall(row["prompt"].splitlines()[0]) if row["prompt"].strip() else []
        if len(ids) != 1 or ids[0] not in docs:
            failures.append((lang, "?", ["document id not found in first line"]))
            continue
        doc = docs[ids[0]]
        if lang == "original":
            expected = qa.translation_row(doc)
            if (row["prompt"].strip(), row["completion"].strip()) != expected:
                failures.append((lang, doc["doc_id"], ["export does not match the uploaded English row"]))
            continue
        if lang not in qa.LANGS:
            failures.append((lang, doc["doc_id"], ["unexpected language"]))
            continue
        try:
            title, sentences, questions = qa.parse_translated(row["prompt"], row["completion"])
        except ValueError as e:
            failures.append((lang, doc["doc_id"], [f"layout lost: {e}"]))
            continue
        problems = qa.verify_translation(doc, title, sentences, questions, lang)
        if problems:
            failures.append((lang, doc["doc_id"], problems))
        elif (doc["doc_id"], lang) in accepted:
            failures.append((lang, doc["doc_id"], ["duplicate translation"]))
        else:
            accepted[(doc["doc_id"], lang)] = (title, sentences, questions)
    return accepted, failures


def examples(doc, lang, title, sentences, questions):
    for i, (q, q_text) in enumerate(zip(doc["questions"], questions), 1):
        yield {"id": f"{doc['doc_id']}-{lang}-{i}", "doc_id": doc["doc_id"], "split": doc["split"],
               "type": doc["type"], "lang": lang, "kind": q["kind"], "gold_index": q["gold_index"],
               "prompt": qa.build_prompt(lang, title, sentences, q_text),
               "gold": qa.gold_completion(lang, sentences, q["gold_index"])}


def main(argv):
    write = "--write" in argv
    paths = [a for a in argv if not a.startswith("--")]
    docs = load_docs()
    rows = []
    for p in paths:
        rows += load_rows(p)
    accepted, failures = check_rows(rows, docs)

    per_lang = Counter(lang for (_, lang) in accepted)
    seen_rows = Counter(r["lang"] for r in rows)
    lines = ["# Translation check", "",
             f"Rows read: {len(rows)} ({dict(seen_rows)})", "",
             "| Language | Translated documents | Passed every check | Dropped |", "|---|---|---|---|"]
    for lang in ("de", "fr", "it"):
        lines.append(f"| {lang} | {seen_rows[lang]} | {per_lang[lang]} | {seen_rows[lang] - per_lang[lang]} |")
    reasons = Counter()
    for lang, doc_id, problems in failures:
        for p in problems:
            reasons[(lang, re.sub(r"^\[\d+\]\s*", "", p).split(":")[0].split(" in line")[0].strip())] += 1
    lines += ["", "## Why documents were dropped", ""]
    lines += [f"- {lang}: {reason} ({n})" for (lang, reason), n in sorted(reasons.items())] or ["- none"]
    lines += ["", "## Every failure", ""]
    lines += [f"- {lang} {doc_id}: {p}" for lang, doc_id, problems in failures for p in problems] or ["- none"]
    report = "\n".join(lines) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(report[:6000])
    if not write:
        return

    (OUT / "verify_report.md").write_text(report, encoding="utf-8", newline="\n")
    all_ex = []
    for doc in docs.values():
        en = (doc["title"], [s["text"] for s in doc["sentences"]], [q["text"] for q in doc["questions"]])
        all_ex += list(examples(doc, "en", *en))
        for lang in ("de", "fr", "it"):
            if (doc["doc_id"], lang) in accepted:
                all_ex += list(examples(doc, lang, *accepted[(doc["doc_id"], lang)]))
    train = [e for e in all_ex if e["split"] == "train"]
    test = [e for e in all_ex if e["split"] != "train"]
    random.Random(7).shuffle(train)
    with open(OUT / "train.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows((e["prompt"], e["gold"]) for e in train)
    with open(OUT / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in train)
    with open(OUT / "test.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in test)
    table = defaultdict(Counter)
    for e in all_ex:
        table[(e["split"], e["lang"])]["answerable" if e["gold_index"] else "unanswerable"] += 1
    print("examples written:")
    for key in sorted(table):
        print(" ", key, dict(table[key]))
    print(f"train {len(train)}  test {len(test)}")


if __name__ == "__main__":
    main(sys.argv[1:])
