import random
import warnings

import pytest

pysbd = pytest.importorskip("pysbd")
warnings.filterwarnings("ignore", category=SyntaxWarning)

import real_train  # noqa: E402


def seg(lang):
    return pysbd.Segmenter(language=lang, clean=False, char_span=True)


def row(question, text, start, rid="1"):
    return {"id": rid, "question": question, "_shift": 0,
            "answers": {"text": [text] if text else [], "answer_start": [start] if text else []}}


BODY = "The tower was built in 1999. It stands in Rottweil, Germany. It is 246 m high."


def test_a_row_with_an_answer_gives_both_forms():
    r = row("Where does the tower stand?", "Rottweil", BODY.index("Rottweil"))
    made, why = real_train.forms(r, "en", "squad_v2", seg("en"), "Tower", BODY,
                                 {"answerable", "removed_unanswerable"})
    assert why is None
    yes, no = made
    assert yes["kind"] == "answerable" and yes["gold"].startswith("[2] It stands in Rottweil")
    assert no["kind"] == "removed_unanswerable" and no["gold"] == "Not in the source."
    assert "Rottweil" not in no["prompt"] and "[2] It is 246 m high." in no["prompt"]


def test_removal_is_dropped_when_the_answer_appears_elsewhere():
    body = "The tower is in Rottweil. Rottweil is old. It is 246 m high."
    r = row("Where is the tower?", "Rottweil", body.index("Rottweil"))
    made, _ = real_train.forms(r, "en", "squad_v2", seg("en"), "Tower", body,
                               {"answerable", "removed_unanswerable"})
    assert [e["kind"] for e in made] == ["answerable"]


def test_written_unanswerable_rows_only_when_wanted():
    r = row("Who painted the tower?", "", 0)
    made, _ = real_train.forms(r, "en", "squad_v2", seg("en"), "Tower", BODY, {"written_unanswerable"})
    assert [e["kind"] for e in made] == ["written_unanswerable"] and made[0]["gold_index"] is None
    made, why = real_train.forms(r, "de", "germanquad", seg("de"), "Tower", BODY, {"answerable"})
    assert made == [] and why == "kind not wanted"


def test_take_respects_each_target():
    pool = [{"kind": "answerable", "n": i} for i in range(5)] + [{"kind": "removed_unanswerable", "n": i} for i in range(2)]
    got = real_train.take(pool, {"answerable": 3, "removed_unanswerable": 4}, random.Random(1))
    kinds = [e["kind"] for e in got]
    assert kinds.count("answerable") == 3 and kinds.count("removed_unanswerable") == 2


def test_leaks_names_every_kind_of_overlap():
    e = {"id": "train-x", "source": "piaf", "lang": "fr", "_title": "Tour_Eiffel",
         "_context": "ctx", "_question": "Où est la tour ?"}
    clean = real_train.leaks([e], set(), set(), set(), set())
    assert not clean
    bad = real_train.leaks([e], {("piaf", "tour eiffel")}, {"ctx"}, {("fr", "où est la tour ?")}, {"train-x"})
    assert set(bad) == {"article also in the test", "passage also in the test",
                        "question also in the test", "id also in the test"}
    # the same title in another set is a different article list
    assert not real_train.leaks([e], {("squad_v2", "tour eiffel")}, set(), set(), set())
