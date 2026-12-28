"""Generate the English source documents and the file that goes to translation.

    python build.py            -> out/docs.jsonl, out/to_translate.csv, out/to_translate_pilot.csv

Every label is correct by construction: an answerable question's sentence is in the
document, an unanswerable question's sentence is not, and its value appears nowhere else.
"""
import csv
import json
import random
import re
from pathlib import Path

import templates as T
from qa import translation_row

OUT = Path(__file__).parent / "out"
SPLITS = [  # (split name, document types, documents per type, random seed)
    ("train", T.SEEN_TYPES, 30, 101),
    ("test_seen", T.SEEN_TYPES, 5, 202),
    ("test_unseen", T.UNSEEN_TYPES, 20, 303),
]


def money(rng, cur, lo, hi, step):
    return f"{cur} {rng.randrange(lo, hi + 1, step):,}.00"


def unit(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def make_value(kind, rng, cur):
    pools = {"company": T.COMPANIES, "person": T.PEOPLE, "city": T.CITIES, "country": T.COUNTRIES,
             "role": T.ROLES, "goods": T.GOODS, "project": T.PROJECTS, "collateral": T.COLLATERAL,
             "purpose": T.PURPOSES, "model": T.MODELS, "excluded": T.EXCLUDED,
             "rooms": ["2", "2.5", "3", "3.5", "4", "4.5", "5"],
             "vat": ["7.7%", "8.1%", "2.6%", "19%", "20%", "22%"],
             "percent_s": ["1%", "1.5%", "2%", "2.5%", "3%", "4%", "5%", "10%"],
             "uptime": ["99.0%", "99.5%", "99.9%", "99.95%"]}
    if kind in pools:
        return rng.choice(pools[kind])
    if kind == "date":
        return f"{rng.randint(1, 28)} {rng.choice(T.MONTHS)} {rng.choice([2026, 2027, 2028])}"
    if kind == "money_s":
        return money(rng, cur, 20, 900, 5)
    if kind == "money_m":
        return money(rng, cur, 900, 9900, 50)
    if kind == "money_l":
        return money(rng, cur, 10000, 95000, 250)
    if kind == "money_xl":
        return money(rng, cur, 100000, 5000000, 25000)
    if kind == "months":
        return unit(rng.choice([1, 2, 3, 6]), "month")
    if kind == "months_l":
        return unit(rng.choice([12, 18, 24, 36, 48, 60]), "month")
    if kind == "days":
        return unit(rng.choice([5, 7, 10, 14, 20, 30, 45, 60, 90]), "day")
    if kind == "hours":
        return unit(rng.choice([1, 2, 4, 8, 12, 24, 48]), "hour")
    if kind == "hours_week":
        return str(rng.choice([38, 40, 41, 42, 45]))
    if kind == "vacation":
        return str(rng.choice([20, 22, 25, 27, 30]))
    if kind == "quantity":
        return str(rng.randrange(10, 5001, 10))
    if kind == "packages":
        return str(rng.randint(2, 60))
    if kind == "weight":
        return str(rng.randint(12, 4800))
    if kind == "count":
        return str(rng.randint(2, 40))
    if kind == "id_inv":
        return f"INV-{rng.choice([2026, 2027, 2028])}-{rng.randint(1, 99999):05d}"
    if kind == "id_po":
        return f"PO-{rng.randint(10000, 99999)}"
    if kind == "id_pol":
        return f"POL-{rng.randint(100000, 999999)}"
    if kind == "id_trk":
        return f"TRK-{rng.randint(10000000, 99999999)}"
    if kind == "id_ser":
        return f"SN-{rng.randint(1000, 9999)}-{rng.randint(10000, 99999)}"
    raise KeyError(kind)


def contains_value(text, value):
    """True if `value` appears in `text` as a whole token (so '6 months' is not found in '36 months')."""
    return re.search(r"(?<![0-9A-Za-z])" + re.escape(value) + r"(?![0-9A-Za-z])", text) is not None


def make_doc(doc_id, split, doc_type, rng):
    slots = T.DOC_TYPES[doc_type]
    cur = rng.choice(["CHF", "EUR"])
    values, used = {}, set()
    for key, kind, *_ in slots:
        for _ in range(1000):
            v = make_value(kind, rng, cur)
            # no value may equal, contain or sit inside another value of the same document
            if not any(contains_value(u, v) or contains_value(v, u) for u in used):
                break
        else:
            raise RuntimeError(f"no free value for {doc_type}.{key}")
        values[key] = v
        used.add(v)

    keys = [s[0] for s in slots]
    partner = {s[0]: s[4] for s in slots}
    while True:
        included = rng.sample(keys, rng.randint(5, 7))
        excluded = [k for k in keys if k not in included]
        near = [k for k in excluded if partner[k] in included]
        plain = [k for k in excluded if partner[k] not in included]
        if near and plain:
            break

    by_key = {s[0]: s for s in slots}
    sentences = []
    for k in included:
        _, kind, sent_variants, _, _ = by_key[k]
        sentences.append({"slot": k, "kind": kind, "value": values[k],
                          "text": rng.choice(sent_variants).format(v=values[k])})

    def question(k, qkind):
        gold = included.index(k) + 1 if k in included else None
        return {"slot": k, "kind": qkind, "gold_index": gold, "text": rng.choice(by_key[k][3])}

    questions = [question(k, "answerable") for k in rng.sample(included, 2)]
    questions.append(question(rng.choice(near), "near_miss"))
    questions.append(question(rng.choice(plain), "absent"))
    rng.shuffle(questions)

    title = f"{T.TITLES[doc_type]} (ref. {doc_id})"
    return {"doc_id": doc_id, "split": split, "type": doc_type, "title": title,
            "sentences": sentences, "questions": questions,
            "missing_values": {q["slot"]: values[q["slot"]] for q in questions if q["gold_index"] is None}}


def build_all():
    docs, n = [], 0
    for split, types, per_type, seed in SPLITS:
        rng = random.Random(seed)
        for doc_type in types:
            for _ in range(per_type):
                n += 1
                docs.append(make_doc(f"D{n:04d}", split, doc_type, rng))
    return docs


def write_csv(path, docs):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        for d in docs:
            w.writerow(translation_row(d))


def main():
    OUT.mkdir(exist_ok=True)
    docs = build_all()
    with open(OUT / "docs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    write_csv(OUT / "to_translate.csv", docs)
    # pilot: one document of each seen type plus two of each unseen type
    pilot, seen = [], {}
    for d in docs:
        cap = 2 if d["type"] in T.UNSEEN_TYPES else 1
        if seen.get(d["type"], 0) < cap:
            pilot.append(d)
            seen[d["type"]] = seen.get(d["type"], 0) + 1
    write_csv(OUT / "to_translate_pilot.csv", pilot)
    by_split = {}
    for d in docs:
        by_split[d["split"]] = by_split.get(d["split"], 0) + 1
    print(f"{len(docs)} documents {by_split}; pilot {len(pilot)} documents")


if __name__ == "__main__":
    main()
