import random
import warnings

import pytest

pysbd = pytest.importorskip("pysbd")
warnings.filterwarnings("ignore", category=SyntaxWarning)

import real_sets  # noqa: E402


def seg(lang):
    return pysbd.Segmenter(language=lang, clean=False, char_span=True)


def row(question, text, start, shift=0, rid="1"):
    return {"id": rid, "question": question, "_shift": shift,
            "answers": {"text": [text] if text else [], "answer_start": [start] if text else []}}


BODY = ("The tower was built in 1999. It stands in Rottweil, Germany.\n"
        "=== History ===\n"
        "Dr. Meier opened it on Jan. 5, 2001. It is 246 m high.")


def test_spans_match_the_text_and_skip_headings():
    spans = real_sets.sentence_spans(BODY, "en", seg("en"))
    sentences = [BODY[a:b] for a, b in spans]
    assert sentences == ["The tower was built in 1999.", "It stands in Rottweil, Germany.",
                         "Dr. Meier opened it on Jan. 5, 2001.", "It is 246 m high."]


def test_locate_finds_the_one_sentence_or_none():
    spans = real_sets.sentence_spans(BODY, "en", seg("en"))
    assert real_sets.locate(spans, BODY.index("Rottweil"), "Rottweil") == 2
    assert real_sets.locate(spans, BODY.index("246"), "246 m") == 4
    crossing = "1999. It stands"
    assert real_sets.locate(spans, BODY.index(crossing), crossing) is None


def test_answerable_example_points_at_the_right_sentence():
    ex, why = real_sets.make_example(row("Where does it stand?", "Rottweil", BODY.index("Rottweil")),
                                     "en", "t", seg("en"), "Tower", BODY, random.Random(0), False)
    assert why is None and ex["kind"] == "answerable" and ex["gold_index"] == 2
    assert ex["gold"] == "[2] It stands in Rottweil, Germany."
    assert "[4] It is 246 m high." in ex["prompt"] and ex["prompt"].endswith("Question: Where does it stand?")


def test_written_unanswerable_question_gets_the_refusal():
    ex, _ = real_sets.make_example(row("Who painted it?", "", 0), "en", "t", seg("en"), "Tower", BODY,
                                   random.Random(0), False)
    assert ex["kind"] == "written_unanswerable" and ex["gold"] == "Not in the source."


class AlwaysRemove(random.Random):
    def random(self):
        return 0.0


def test_removal_drops_the_answer_sentence():
    ex, _ = real_sets.make_example(row("How high is it?", "246 m", BODY.index("246")), "en", "t", seg("en"),
                                   "Tower", BODY, AlwaysRemove(), True)
    assert ex["kind"] == "removed_unanswerable" and ex["gold_index"] is None
    assert "246" not in ex["prompt"]
    assert ex["prompt"].count("[3]") == 1 and "[4]" not in ex["prompt"]


def test_removal_is_refused_when_the_answer_appears_elsewhere():
    body = "The tower is in Rottweil. Rottweil is a town in Germany. It is 246 m high."
    ex, _ = real_sets.make_example(row("Where is the tower?", "Rottweil", body.index("Rottweil")), "en", "t",
                                   seg("en"), "Tower", body, AlwaysRemove(), True)
    assert ex["kind"] == "answerable" and ex["gold_index"] == 1


def test_answer_crossing_two_sentences_is_left_out():
    crossing = "1999. It stands"
    ex, why = real_sets.make_example(row("?", crossing, BODY.index(crossing)), "en", "t", seg("en"), "Tower",
                                     BODY, random.Random(0), False)
    assert ex is None and "one sentence" in why


def test_germanquad_title_line_shifts_the_offset():
    context = "Aufzugsanlage\n\nDer Turm steht in Rottweil. Er ist 246 m hoch."
    title, body, shift = real_sets.split_title(context)
    assert title == "Aufzugsanlage" and shift == len("Aufzugsanlage") + 1
    ex, _ = real_sets.make_example(row("Wo steht der Turm?", "Rottweil", context.index("Rottweil"), shift),
                                   "de", "g", seg("de"), title, body, random.Random(0), False)
    assert ex["gold"] == "[1] Der Turm steht in Rottweil."
    assert ex["prompt"].endswith("Frage: Wo steht der Turm?")
