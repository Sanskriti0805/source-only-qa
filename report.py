"""Score saved answers against out/test.jsonl.

    python -I report.py out/answers_base.jsonl out/answers_tuned.jsonl

For each answers file: how often the model cites the right sentence when the document has the
answer, and how often it makes something up when the document does not.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import qa  # noqa: E402


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n, as (low, high)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def score(examples, answers):
    """rows[(group_name, group_value)] = Counter of outcomes, split by answerable / unanswerable."""
    rows = defaultdict(lambda: {"answerable": Counter(), "unanswerable": Counter()})
    missing = 0
    for e in examples:
        if e["id"] not in answers:
            missing += 1
            continue
        out = answers[e["id"]]
        side = "answerable" if e["gold_index"] else "unanswerable"
        outcome = qa.classify(out, e["gold_index"])
        exact = qa.exact(out, e["gold"])
        groups = [("all", "all"), ("split", e["split"]), ("lang", e["lang"])]
        if side == "unanswerable":
            groups.append(("kind", e["kind"]))
        for g in groups:
            rows[g][side][outcome] += 1
            rows[g][side]["_n"] += 1
            rows[g][side]["_exact"] += exact
    return rows, missing


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% ({100 * lo:.0f}-{100 * hi:.0f})" if n else "-"


def table(rows):
    lines = ["| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence "
             "| No answer: correctly refused | No answer: made up | Exact match |",
             "|---|---|---|---|---|---|---|"]
    order = {"all": 0, "split": 1, "lang": 2, "kind": 3}
    for (g, v) in sorted(rows, key=lambda k: (order[k[0]], k[1])):
        a, u = rows[(g, v)]["answerable"], rows[(g, v)]["unanswerable"]
        na, nu = a["_n"], u["_n"]
        wrong = a["wrong_sentence"] + a["no_citation"]
        exact = a["_exact"] + u["_exact"]
        lines.append(f"| {g}: {v} | {pct(a['correct'], na)} | {pct(a['refused'], na)} | {pct(wrong, na)} "
                     f"| {pct(u['correct'], nu)} | {pct(u['made_up'], nu)} | {pct(exact, na + nu)} |")
    return "\n".join(lines)


def main(paths):
    sys.stdout.reconfigure(encoding="utf-8")
    test = HERE / "out" / "test.jsonl"
    if "--test" in paths:           # python -I report.py --test out/real_test.jsonl answers...
        i = paths.index("--test")
        test = Path(paths[i + 1])
        paths = paths[:i] + paths[i + 2:]
    examples = [json.loads(l) for l in open(test, encoding="utf-8")]
    for p in paths:
        answers = {}
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                answers[r["id"]] = r["output"]
        rows, missing = score(examples, answers)
        print(f"\n## {Path(p).name}  ({len(answers)} answers, {missing} test questions unanswered)\n")
        print("Brackets are 95% Wilson intervals, in percent.\n")
        print(table(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
