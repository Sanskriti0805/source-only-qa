"""Turning the model's raw reply into something a caller can rely on."""
import json
from pathlib import Path

import pytest

import qa
from serve.answer import BadRequest, check_request, interpret

DOC = ["The rent is EUR 900.", "The lease runs until 14 August 2027.", "The tenant is Ana Keller."]


def test_a_cited_sentence_copied_exactly_is_an_answer():
    r = interpret("[2] The lease runs until 14 August 2027.", DOC)
    assert r == {"status": "answer", "sentence": 2, "quote": "The lease runs until 14 August 2027."}


def test_the_refusal_in_each_language_is_not_in_source():
    for lang in qa.LANGS:
        assert interpret(qa.REFUSAL[lang], DOC) == {"status": "not_in_source", "sentence": None, "quote": None}


def test_a_quote_that_differs_from_the_document_is_unverified():
    r = interpret("[2] The lease runs until 14 August 2028.", DOC)
    assert r["status"] == "unverified" and r["sentence"] == 2


def test_a_sentence_number_the_document_does_not_have_is_unverified():
    assert interpret("[9] Something else.", DOC)["status"] == "unverified"


def test_a_reply_with_neither_a_number_nor_a_refusal_is_unparsed():
    assert interpret("The tenant is Ana Keller.", DOC) == {"status": "unparsed", "sentence": None, "quote": None}


def test_a_reply_that_both_cites_and_refuses_is_unverified():
    assert interpret("[1] The rent is EUR 900. Not in the source.", DOC)["status"] == "unverified"


def test_surrounding_whitespace_and_a_think_block_are_ignored():
    assert interpret("<think>hm</think>\n[1] The rent is EUR 900.\n", DOC)["status"] == "answer"


def test_a_good_request_passes_and_gives_the_training_prompt():
    prompt = check_request({"lang": "en", "title": "Lease", "sentences": DOC, "question": "Who is the tenant?"})
    assert prompt == qa.build_prompt("en", "Lease", DOC, "Who is the tenant?")


@pytest.mark.parametrize("change, word", [
    ({"lang": "es"}, "lang"),
    ({"sentences": []}, "sentences"),
    ({"sentences": ["x"] * 41}, "sentences"),
    ({"sentences": ["ok", ""]}, "sentences"),
    ({"sentences": ["line one\nline two"]}, "sentences"),
    ({"question": "  "}, "question"),
    ({"title": 7}, "title"),
    ({"sentences": ["x" * 20001]}, "long"),
])
def test_a_bad_request_is_refused_with_the_reason(change, word):
    body = {"lang": "en", "title": "Lease", "sentences": DOC, "question": "Who?"}
    body.update(change)
    with pytest.raises(BadRequest, match=word):
        check_request(body)


def test_the_canary_questions_rebuild_the_exact_prompts_the_model_was_tested_on():
    """The service must ask the model in the format it was trained and measured on."""
    canary = Path(__file__).parent / "canary.jsonl"
    test = {json.loads(l)["id"]: json.loads(l) for l in
            open(Path(__file__).parent.parent / "out" / "test.jsonl", encoding="utf-8")}
    rows = [json.loads(l) for l in open(canary, encoding="utf-8")]
    assert len(rows) >= 40
    for row in rows:
        assert check_request(row["request"]) == test[row["id"]]["prompt"]


def test_a_quote_that_differs_only_in_apostrophe_style_is_an_answer_and_returns_the_documents_own_text():
    """Found by the Swiss-law test: the model straightens typographic apostrophes in French and Italian."""
    doc = ["L\u2019employeur paie le salaire \u00e0 la fin du mois.", "Le d\u00e9lai est de 30\u00a0jours."]
    assert interpret("[1] L'employeur paie le salaire \u00e0 la fin du mois.", doc) == {
        "status": "answer", "sentence": 1, "quote": "L\u2019employeur paie le salaire \u00e0 la fin du mois."}
    assert interpret("[2] Le d\u00e9lai est de 30 jours.", doc)["status"] == "answer"


def test_a_changed_word_is_still_unverified_whatever_the_apostrophes():
    doc = ["L\u2019employeur paie le salaire."]
    assert interpret("[1] L'employ\u00e9 paie le salaire.", doc)["status"] == "unverified"
