"""A test on real legal text in all four languages: the Swiss Code of Obligations.

The Code (SR 220) is published by the Swiss Confederation in German, French and Italian, with
an unofficial English translation, article for article. That gives the same passages in every
language the model answers in, including Italian, which the public question sets do not cover.

    python -I swiss_law.py passages   # choose the articles, write them out for question writing
    python -I swiss_law.py check de   # while writing questions: what is wrong, one language
    python -I swiss_law.py build      # check every written question, write out/swiss_or_test.jsonl

Files (not in the repository; Swiss federal law is not under copyright):
    downloads/swiss_or/<lang>/or.xml  from fedlex.data.admin.ch, version in force from 1 Oct 2026

How a question becomes two test rows:
- asked against its own article, the answer is sentence k ("answerable");
- asked against a nearby article that does not contain the answer text, the right reply is the
  refusal ("other_article"). This is the near miss a contract reviewer meets: the right kind
  of clause, the wrong clause.
"""
import hashlib
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import qa  # noqa: E402

NS = "{http://docs.oasis-open.org/legaldocml/ns/akn/3.0}"
CODE = {"en": "Code of Obligations", "de": "Obligationenrecht", "fr": "Code des obligations",
        "it": "Codice delle obbligazioni"}
SEED = 20270102
N_ARTICLES = 120
MIN_SENTENCES, MAX_SENTENCES, MAX_SENTENCE_CHARS = 3, 10, 600


def _text(el):
    """Text of an element without its footnotes."""
    if el.tag == NS + "authorialNote":
        return ""
    return (el.text or "") + "".join(_text(child) + (child.tail or "") for child in el)


def _clean(text):
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def articles(path):
    data = Path(path).read_bytes()
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError(f"{path} has a DOCTYPE or entity declaration; not parsing it")
    out = {}
    for art in ET.fromstring(data).iter(NS + "article"):
        num = art.find(NS + "num")
        blocks = art.findall(NS + "paragraph") or [art]
        paragraphs = [_clean(" ".join(_text(c) for c in b.findall(NS + "content"))) for b in blocks]
        out[art.get("eId")] = {"num": _clean(_text(num)) if num is not None else "",
                               "paragraphs": [p for p in paragraphs if p],
                               "has_list": art.find(f".//{NS}blockList") is not None}
    return out


def choose(by_lang, n, min_sentences, max_sentences, seed):
    """by_lang: language -> article id -> sentences. Articles that line up in every language."""
    first = by_lang[qa.LANGS[0]]
    fits = []
    for aid, sentences in first.items():
        versions = [by_lang[lang].get(aid) for lang in qa.LANGS]
        if any(v is None or len(v) != len(sentences) for v in versions):
            continue
        if not min_sentences <= len(sentences) <= max_sentences:
            continue
        if any(len(s) > MAX_SENTENCE_CHARS for v in versions for s in v):
            continue
        fits.append(aid)
    rng = random.Random(seed)
    picked = set(rng.sample(fits, min(n, len(fits))))
    return [{"id": aid, "target": rng.randint(1, len(first[aid]))} for aid in fits if aid in picked]


def check_item(sentences, k, question, answer):
    """None if the question is usable, otherwise what is wrong with it."""
    if not 1 <= k <= len(sentences):
        return f"no sentence {k}"
    if not answer or not answer.strip():
        return "empty answer"
    if not question.strip().endswith("?"):
        return "no question mark"
    if len(question.strip()) < 12:
        return "question too short"
    if re.search(r"\[\d+\]", question):
        return "mentions a sentence number"
    if answer not in sentences[k - 1]:
        return f"answer text not in sentence {k}"
    low = answer.casefold()
    if any(low in s.casefold() for i, s in enumerate(sentences, 1) if i != k):
        return "answer text also in another sentence"
    if low in question.casefold():
        return "question gives the answer away"
    return None


def title_for(lang, num):
    return f"{CODE[lang]}, {num}"


def assemble(lang, chosen, law, items):
    """law: article id -> {"num", "sentences"}; items: article id -> {"question", "answer"}."""
    rows, ids = [], [c["id"] for c in chosen]
    for pos, c in enumerate(chosen):
        item = items.get(c["id"])
        if not item:
            continue
        own = law[c["id"]]
        base = {"doc_id": c["id"], "split": "swiss_or", "type": "law", "lang": lang,
                "answer_texts": [item["answer"]]}
        rows.append({"id": f"or-{lang}-{c['id']}-own", **base, "kind": "answerable", "gold_index": c["target"],
                     "prompt": qa.build_prompt(lang, title_for(lang, own["num"]), own["sentences"], item["question"]),
                     "gold": qa.gold_completion(lang, own["sentences"], c["target"])})
        for other_id in ids[pos + 1:] + ids[:pos]:            # nearest following article first
            other = law[other_id]
            if item["answer"].casefold() not in " ".join(other["sentences"]).casefold():
                rows.append({"id": f"or-{lang}-{c['id']}-other", **base, "kind": "other_article", "gold_index": None,
                             "shown_doc_id": other_id,
                             "prompt": qa.build_prompt(lang, title_for(lang, other["num"]), other["sentences"],
                                                       item["question"]),
                             "gold": qa.REFUSAL[lang]})
                break
    return rows


# ---------- command line ----------

def load_law():
    import pysbd

    law, counts = {}, {}
    for lang in qa.LANGS:
        segmenter = pysbd.Segmenter(language=lang, clean=False)
        raw = articles(HERE / "downloads" / "swiss_or" / lang / "or.xml")
        law[lang] = {aid: {"num": a["num"], "sentences": [s.strip() for p in a["paragraphs"]
                                                          for s in segmenter.segment(p) if s.strip()]}
                     for aid, a in raw.items() if a["paragraphs"] and not a["has_list"]}
        counts[lang] = {"articles": len(raw), "with text and no list": len(law[lang])}
    return law, counts


def pick(law):
    return choose({lang: {aid: a["sentences"] for aid, a in law[lang].items()} for lang in qa.LANGS},
                  N_ARTICLES, MIN_SENTENCES, MAX_SENTENCES, SEED)


def main(argv):
    out = HERE / "out"
    law, counts = load_law()
    chosen = pick(law)
    if argv[:1] == ["passages"]:
        for lang in qa.LANGS:
            rows = [{"id": c["id"], "title": title_for(lang, law[lang][c["id"]]["num"]), "target": c["target"],
                     "sentences": law[lang][c["id"]]["sentences"]} for c in chosen]
            (out / f"swiss_or_passages_{lang}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(counts)
        print(f"chose {len(chosen)} articles; wrote out/swiss_or_passages_<lang>.json")
        return 0
    if argv[:1] == ["check"] and len(argv) == 2 and argv[1] in qa.LANGS:      # one language, while writing
        lang = argv[1]
        written = {}
        for line in open(out / f"swiss_or_questions_{lang}.jsonl", encoding="utf-8"):
            if line.strip():
                q = json.loads(line)
                written[q["id"]] = q
        bad = 0
        for c in chosen:
            q = written.get(c["id"])
            problem = "no question written" if q is None else check_item(
                law[lang][c["id"]]["sentences"], c["target"], q.get("question", ""), q.get("answer", ""))
            if problem:
                bad += 1
                print(f"{c['id']}: {problem}")
        print(f"{lang}: {len(chosen) - bad} of {len(chosen)} usable, {bad} to fix")
        return 0
    if argv[:1] == ["build"]:
        rows, lines = [], ["# Swiss Code of Obligations test set", "",
                           f"Articles chosen: {len(chosen)} (seed {SEED}; {MIN_SENTENCES} to {MAX_SENTENCES} sentences, "
                           "no lists, same number of sentences in all four languages).", ""]
        for lang in qa.LANGS:
            written = {}
            for line in open(out / f"swiss_or_questions_{lang}.jsonl", encoding="utf-8"):
                if line.strip():
                    q = json.loads(line)
                    written[q["id"]] = q
            items, rejected = {}, []
            for c in chosen:
                q = written.get(c["id"])
                problem = "no question written" if q is None else check_item(
                    law[lang][c["id"]]["sentences"], c["target"], q.get("question", ""), q.get("answer", ""))
                if problem:
                    rejected.append((c["id"], problem))
                else:
                    items[c["id"]] = q
            made = assemble(lang, chosen, law[lang], items)
            rows += made
            kinds = {k: sum(r["kind"] == k for r in made) for k in ("answerable", "other_article")}
            lines.append(f"- {lang}: {len(items)} questions kept, {len(rejected)} rejected; rows: {kinds}")
            lines += [f"  - rejected {aid}: {why}" for aid, why in rejected]
        path = out / "swiss_or_test.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines += ["", f"Total rows: {len(rows)}. sha256 of out/swiss_or_test.jsonl: `{digest}`"]
        (out / "swiss_or_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print("\n".join(lines))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
