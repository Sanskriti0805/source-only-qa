"""The Swiss-law test set: reading the law files, choosing articles, checking questions."""
import random

import pytest

import qa
from swiss_law import articles, assemble, check_item, choose, title_for

AKN = """<?xml version="1.0" encoding="UTF-8"?>
<akomaNtoso xmlns="http://docs.oasis-open.org/legaldocml/ns/akn/3.0"><act><body>
<article eId="art_1"><num><b>Art. 1</b></num>
  <paragraph eId="art_1/para_1"><num>1</num><content><p>\u00a0First sentence here.<authorialNote><p>Amended 2020.</p></authorialNote> Second
   sentence here.</p></content></paragraph>
  <paragraph eId="art_1/para_2"><num>2</num><content><p>Third sentence here.</p></content></paragraph></article>
<article eId="art_2_a"><num><b>Art. 2</b><i>a</i><authorialNote><p>Inserted 1993.</p></authorialNote></num>
  <paragraph eId="art_2_a/para_1"><num>1</num><content><blockList><listIntroduction>A list:</listIntroduction>
   <item><num>a.</num><p>one;</p></item></blockList></content></paragraph></article>
<article eId="art_3"><num><b>Art. 3</b></num></article>
</body></act></akomaNtoso>"""


@pytest.fixture
def law(tmp_path):
    path = tmp_path / "or.xml"
    path.write_text(AKN, encoding="utf-8")
    return articles(path)


def test_articles_are_read_by_id_with_their_number_and_paragraph_text(law):
    assert law["art_1"]["num"] == "Art. 1"
    assert law["art_1"]["paragraphs"] == ["First sentence here. Second sentence here.", "Third sentence here."]
    assert law["art_2_a"]["num"] == "Art. 2a"


def test_footnotes_are_left_out_of_the_text(law):
    assert "Amended" not in " ".join(law["art_1"]["paragraphs"])


def test_an_article_with_a_list_is_marked_and_an_empty_one_has_no_text(law):
    assert law["art_2_a"]["has_list"] and not law["art_1"]["has_list"]
    assert law["art_3"]["paragraphs"] == []


def test_a_file_that_declares_entities_is_refused(tmp_path):
    path = tmp_path / "bad.xml"
    path.write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><x>&a;</x>', encoding="utf-8")
    with pytest.raises(ValueError, match="DOCTYPE"):
        articles(path)


def passages(counts):
    """Four languages, article id -> sentences, with the given number of sentences per language."""
    return {lang: {aid: [f"{lang} {aid} sentence {i}." for i in range(n[j] if isinstance(n, tuple) else n)]
                   for aid, n in counts.items()} for j, lang in enumerate(qa.LANGS)}


def test_choose_keeps_articles_with_the_same_number_of_sentences_in_every_language():
    by_lang = passages({"a": 3, "b": (3, 3, 4, 3), "c": 2, "d": 5, "e": 11})
    picked = choose(by_lang, n=10, min_sentences=3, max_sentences=10, seed=1)
    assert sorted(p["id"] for p in picked) == ["a", "d"]
    assert all(1 <= p["target"] <= len(by_lang["en"][p["id"]]) for p in picked)


def test_choose_is_repeatable_and_keeps_the_laws_order():
    by_lang = passages({f"art_{i:03d}": 4 for i in range(50)})
    first = choose(by_lang, n=12, min_sentences=3, max_sentences=10, seed=7)
    assert first == choose(by_lang, n=12, min_sentences=3, max_sentences=10, seed=7)
    assert [p["id"] for p in first] == sorted(p["id"] for p in first) and len(first) == 12


def test_choose_skips_articles_with_an_overlong_sentence():
    by_lang = passages({"a": 3, "b": 3})
    by_lang["fr"]["b"][1] = "x" * 601
    assert [p["id"] for p in choose(by_lang, n=5, min_sentences=3, max_sentences=10, seed=1)] == ["a"]


DOC = ["The tenant must pay the rent at the end of each month.", "The deposit may not exceed three months' rent.",
       "The landlord must keep the deposit in a bank account."]


def test_a_sound_question_passes():
    assert check_item(DOC, 2, "How large may the deposit be at most?", "three months' rent") is None


@pytest.mark.parametrize("k, question, answer, word", [
    (2, "How large may the deposit be at most?", "four months' rent", "not in sentence"),
    (2, "What may not exceed three months' rent?", "deposit", "another sentence"),
    (2, "Is three months' rent the limit?", "three months' rent", "gives the answer away"),
    (2, "How large may the deposit be at most", "three months' rent", "question mark"),
    (2, "How large may the deposit be at most?", "", "empty"),
    (2, "According to sentence [2], how large may it be?", "three months' rent", "sentence number"),
    (2, "How?", "three months' rent", "too short"),
    (5, "How large may the deposit be at most?", "three months' rent", "no sentence 5"),
])
def test_a_flawed_question_is_refused_with_the_reason(k, question, answer, word):
    assert word in check_item(DOC, k, question, answer)


def test_titles_name_the_code_in_each_language():
    assert title_for("de", "Art. 257d") == "Obligationenrecht, Art. 257d"
    assert title_for("it", "Art. 257d") == "Codice delle obbligazioni, Art. 257d"


def test_assemble_pairs_each_question_with_its_own_article_and_with_a_neighbour_that_lacks_the_answer():
    chosen = [{"id": "a", "target": 2}, {"id": "b", "target": 1}, {"id": "c", "target": 3}]
    law = {"a": {"num": "Art. 1", "sentences": ["A one.", "The limit is ten days.", "A three."]},
           "b": {"num": "Art. 2", "sentences": ["Notice is ten days here too.", "B two.", "B three."]},
           "c": {"num": "Art. 3", "sentences": ["C one.", "C two.", "The fee is CHF 50."]}}
    items = {"a": {"question": "How long is the limit?", "answer": "ten days"},
             "b": {"question": "How long is the notice?", "answer": "ten days"},
             "c": {"question": "How much is the fee?", "answer": "CHF 50"}}
    rows = assemble("en", chosen, law, items)
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == 6
    own = by_id["or-en-a-own"]
    assert own["gold_index"] == 2 and own["gold"] == "[2] The limit is ten days." and own["kind"] == "answerable"
    assert own["prompt"] == qa.build_prompt("en", "Code of Obligations, Art. 1", law["a"]["sentences"], "How long is the limit?")
    # a's answer "ten days" also appears in b, so a's question is moved on to c instead
    other = by_id["or-en-a-other"]
    assert other["gold_index"] is None and other["gold"] == "Not in the source." and other["kind"] == "other_article"
    assert other["prompt"] == qa.build_prompt("en", "Code of Obligations, Art. 3", law["c"]["sentences"], "How long is the limit?")
    assert all(r["lang"] == "en" and r["split"] == "swiss_or" for r in rows)


def test_assemble_leaves_out_an_article_without_a_question():
    chosen = [{"id": "a", "target": 1}, {"id": "b", "target": 1}]
    law = {"a": {"num": "Art. 1", "sentences": ["A one.", "A two.", "A three."]},
           "b": {"num": "Art. 2", "sentences": ["B one.", "B two.", "B three."]}}
    rows = assemble("en", chosen, law, {"a": {"question": "What is first in A?", "answer": "A one"}})
    assert {r["id"] for r in rows} == {"or-en-a-own", "or-en-a-other"}
