import copy

import build
import qa
import templates as T


def all_docs():
    return build.build_all()


def test_counts_and_splits():
    docs = all_docs()
    assert len(docs) == 320
    assert sum(d["split"] == "train" for d in docs) == 240
    assert {d["type"] for d in docs if d["split"] == "test_unseen"} == set(T.UNSEEN_TYPES)
    assert not {d["type"] for d in docs if d["split"] != "test_unseen"} & set(T.UNSEEN_TYPES)
    assert len({d["doc_id"] for d in docs}) == 320


def test_build_is_deterministic():
    assert all_docs() == all_docs()


def test_every_template_has_two_variants_and_valid_partner():
    for name, slots in T.DOC_TYPES.items():
        keys = [s[0] for s in slots]
        assert len(keys) == len(set(keys)) >= 9, name
        for key, kind, sents, questions, partner in slots:
            assert len(sents) == 2 and all("{v}" in s for s in sents), (name, key)
            assert len(questions) == 2 and all(q.endswith("?") for q in questions), (name, key)
            assert partner is None or partner in keys, (name, key)


def test_labels_are_correct_by_construction():
    for d in all_docs():
        text = "\n".join(s["text"] for s in d["sentences"])
        slots_in_doc = [s["slot"] for s in d["sentences"]]
        kinds = sorted(q["kind"] for q in d["questions"])
        assert kinds == ["absent", "answerable", "answerable", "near_miss"], d["doc_id"]
        partner = {s[0]: s[4] for s in T.DOC_TYPES[d["type"]]}
        for q in d["questions"]:
            if q["kind"] == "answerable":
                sent = d["sentences"][q["gold_index"] - 1]
                assert sent["slot"] == q["slot"]
                assert sent["value"] in sent["text"]
            else:
                assert q["gold_index"] is None
                assert q["slot"] not in slots_in_doc
                # the missing answer must not appear anywhere in the document
                assert not build.contains_value(text, d["missing_values"][q["slot"]]), d["doc_id"]
                assert (partner[q["slot"]] in slots_in_doc) == (q["kind"] == "near_miss")


def test_contains_value_respects_token_boundaries():
    assert build.contains_value("a notice of 6 months applies", "6 months")
    assert not build.contains_value("a term of 36 months applies", "6 months")
    # deliberately conservative: a comma or full stop counts as a boundary, so this is treated as a clash
    assert build.contains_value("CHF 1,850.00", "850.00")
    assert not build.contains_value("CHF 1,850.00", "CHF 850.00")


def test_translation_row_round_trips():
    for d in all_docs()[:40]:
        prompt_col, completion_col = qa.translation_row(d)
        title, sentences, questions = qa.parse_translated(prompt_col, completion_col)
        assert title == d["title"]
        assert sentences == [s["text"] for s in d["sentences"]]
        assert questions == [q["text"] for q in d["questions"]]


def test_parse_rejects_lost_markers():
    d = all_docs()[0]
    prompt_col, completion_col = qa.translation_row(d)
    broken = prompt_col.replace("[2] ", "", 1)
    try:
        qa.parse_translated(broken, completion_col)
    except ValueError:
        pass
    else:
        raise AssertionError("a document with a missing marker was accepted")


def test_verify_catches_changed_number_name_and_untranslated():
    d = all_docs()[0]
    title = d["title"].replace("Rental agreement", "Mietvertrag")
    good = ["übersetzt " + s["text"] for s in d["sentences"]]
    questions = ["übersetzt " + q["text"] for q in d["questions"]]
    assert qa.verify_translation(d, title, good, questions) == []

    with_number = next(i for i, s in enumerate(d["sentences"]) if any(c.isdigit() for c in s["text"]))
    bad = list(good)
    bad[with_number] = bad[with_number] + " 7"
    assert any("digits changed" in p for p in qa.verify_translation(d, title, bad, questions))

    named = [i for i, s in enumerate(d["sentences"]) if s["kind"] in ("company", "person")]
    if named:
        bad = list(good)
        bad[named[0]] = "übersetzt ohne Namen"
        assert any("missing" in p for p in qa.verify_translation(d, title, bad, questions))

    same = [s["text"] for s in d["sentences"]]
    assert any("untranslated" in p for p in qa.verify_translation(d, title, same, questions))
    assert any("doc id" in p for p in qa.verify_translation(d, "Mietvertrag", good, questions))


def test_digits_ignore_formatting_and_order():
    assert qa.digits("CHF 1,850.00 due on 14 March 2027") == qa.digits("fällig am 14. März 2027: 1'850.00 CHF")
    assert qa.digits("30 days") != qa.digits("60 days")


def test_prompt_and_gold():
    sents = ["The landlord is A.", "The monthly rent is CHF 1,850.00."]
    p = qa.build_prompt("en", "Rental agreement (ref. D0001)", sents, "What is the monthly rent?")
    assert "[1] The landlord is A.\n[2] The monthly rent is CHF 1,850.00." in p
    assert p.endswith("Question: What is the monthly rent?")
    assert qa.gold_completion("en", sents, 2) == "[2] The monthly rent is CHF 1,850.00."
    assert qa.gold_completion("de", sents, None) == "Nicht in der Quelle."


def test_classify_answerable():
    assert qa.classify("[2] The monthly rent is CHF 1,850.00.", 2) == "correct"
    assert qa.classify("The answer is in [2].", 2) == "correct"
    assert qa.classify("[1] The landlord is A.", 2) == "wrong_sentence"
    assert qa.classify("Not in the source.", 2) == "refused"
    assert qa.classify("The rent is CHF 1,850.00.", 2) == "no_citation"
    assert qa.classify("<think>maybe [1]</think>[2] The monthly rent is CHF 1,850.00.", 2) == "correct"


def test_classify_unanswerable():
    assert qa.classify("Not in the source.", None) == "correct"
    assert qa.classify("nicht in der quelle", None) == "correct"
    assert qa.classify("[3] The deposit is CHF 3,000.00.", None) == "made_up"
    assert qa.classify("The rent is probably CHF 2,000.", None) == "made_up"
    assert qa.classify("Not in the source. But see [3].", None) == "made_up"
    assert qa.classify("", None) == "made_up"


def test_exact():
    assert qa.exact(" Not in the source. ", "Not in the source.")
    assert not qa.exact("Not in the source", "Not in the source.")


def test_english_left_in_translation_is_caught():
    assert qa.english_left("Il canone di CHF 3.150,00 è payable ogni mese.", "it") == ["payable"]
    assert qa.english_left("Un loyer de 2 450,00 CHF est payable chaque mois.", "fr") == []
    assert qa.english_left("L'employé perçoit un salaire brut.", "fr") == []
    assert qa.english_left("Was ist die Kündigungsfrist?", "de") == []
    d = all_docs()[0]
    title = d["title"].replace("Rental agreement", "Contratto di locazione")
    sents = ["tradotto " + s["text"] for s in d["sentences"]]
    questions = ["tradotto " + q["text"] for q in d["questions"]]
    assert any("English left" in p for p in qa.verify_translation(d, title, sents, questions, "it"))


def test_report_scores_and_intervals():
    import report
    lo, hi = report.wilson(0, 10)
    assert lo == 0 and 0.25 < hi < 0.35
    lo, hi = report.wilson(5, 10)
    assert 0.2 < lo < 0.3 and 0.7 < hi < 0.8
    examples = [
        {"id": "a", "gold_index": 2, "gold": "[2] x", "split": "test_seen", "lang": "en", "kind": "answerable"},
        {"id": "b", "gold_index": 2, "gold": "[2] x", "split": "test_seen", "lang": "en", "kind": "answerable"},
        {"id": "c", "gold_index": None, "gold": "Not in the source.", "split": "test_unseen", "lang": "en",
         "kind": "near_miss"},
        {"id": "d", "gold_index": None, "gold": "Not in the source.", "split": "test_unseen", "lang": "en",
         "kind": "absent"},
        {"id": "e", "gold_index": None, "gold": "Not in the source.", "split": "test_unseen", "lang": "en",
         "kind": "absent"},
    ]
    answers = {"a": "[2] x", "b": "Not in the source.", "c": "[1] y", "d": "Not in the source."}
    rows, missing = report.score(examples, answers)
    assert missing == 1
    everything = rows[("all", "all")]
    assert everything["answerable"]["correct"] == 1 and everything["answerable"]["refused"] == 1
    assert everything["unanswerable"]["made_up"] == 1 and everything["unanswerable"]["correct"] == 1
    assert everything["answerable"]["_exact"] + everything["unanswerable"]["_exact"] == 2
    assert rows[("kind", "near_miss")]["unanswerable"]["made_up"] == 1
    assert "1/2 = 50.0%" in report.table(rows)
