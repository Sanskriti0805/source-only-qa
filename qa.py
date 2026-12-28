"""Shared pieces: prompt format, translation round-trip, checks, scoring."""
import re

LANGS = ["en", "de", "fr", "it"]

# Drafted with Claude, not reviewed by a native speaker. Swiss spelling in German (ss, no eszett).
INSTRUCTION = {
    "en": ("Answer the question using only the document below. If a sentence in the document states the "
           "answer, reply with that one sentence, copied exactly, including its number in square brackets. "
           "If the document does not state the answer, reply exactly: Not in the source."),
    "de": ("Beantworte die Frage ausschliesslich anhand des folgenden Dokuments. Wenn ein Satz im Dokument "
           "die Antwort enthält, gib genau diesen einen Satz wörtlich wieder, einschliesslich seiner Nummer "
           "in eckigen Klammern. Wenn das Dokument die Antwort nicht enthält, antworte genau: "
           "Nicht in der Quelle."),
    "fr": ("Réponds à la question en utilisant uniquement le document ci-dessous. Si une phrase du document "
           "donne la réponse, recopie exactement cette seule phrase, avec son numéro entre crochets. "
           "Si le document ne donne pas la réponse, réponds exactement : Pas dans la source."),
    "it": ("Rispondi alla domanda usando solo il documento qui sotto. Se una frase del documento contiene "
           "la risposta, riporta esattamente quella sola frase, con il suo numero tra parentesi quadre. "
           "Se il documento non contiene la risposta, rispondi esattamente: Non presente nella fonte."),
}
REFUSAL = {"en": "Not in the source.", "de": "Nicht in der Quelle.",
           "fr": "Pas dans la source.", "it": "Non presente nella fonte."}
QUESTION_LABEL = {"en": "Question:", "de": "Frage:", "fr": "Question :", "it": "Domanda:"}

MARKER = re.compile(r"^\[(\d+)\]\s*(.*\S)\s*$")
QLINE = re.compile(r"^(\d+)\)\s*(.*\S)\s*$")


# ---------- final prompt / completion ----------

def build_prompt(lang, title, sentences, question):
    doc = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences, 1))
    return f"{INSTRUCTION[lang]}\n\n{title}\n{doc}\n\n{QUESTION_LABEL[lang]} {question}"


def gold_completion(lang, sentences, gold_index):
    if gold_index is None:
        return REFUSAL[lang]
    return f"[{gold_index}] {sentences[gold_index - 1]}"


# ---------- translation round-trip ----------

def translation_row(doc):
    """(prompt_col, completion_col) for one document: sentences in one cell, questions in the other."""
    lines = [doc["title"]] + [f"[{i}] {s['text']}" for i, s in enumerate(doc["sentences"], 1)]
    questions = [f"{i}) {q['text']}" for i, q in enumerate(doc["questions"], 1)]
    return "\n".join(lines), "\n".join(questions)


def parse_translated(prompt_col, completion_col):
    """Return (title, [sentence, ...], [question, ...]). Raise ValueError if the layout was lost."""
    lines = [l.strip() for l in prompt_col.strip().splitlines() if l.strip()]
    if not lines or MARKER.match(lines[0]):
        raise ValueError("title line missing")
    title, sentences = lines[0], []
    for expected, line in enumerate(lines[1:], 1):
        m = MARKER.match(line)
        if not m:
            raise ValueError(f"line {expected} has no [n] marker: {line[:40]!r}")
        if int(m.group(1)) != expected:
            raise ValueError(f"marker out of order: expected [{expected}], got [{m.group(1)}]")
        sentences.append(m.group(2))
    questions = []
    qlines = [l.strip() for l in completion_col.strip().splitlines() if l.strip()]
    for expected, line in enumerate(qlines, 1):
        m = QLINE.match(line)
        if not m or int(m.group(1)) != expected:
            raise ValueError(f"question line {expected} lost its numbering: {line[:40]!r}")
        questions.append(m.group(2))
    return title, sentences, questions


def digits(text):
    """Sorted digit characters of a string. Survives reordering and reformatting (1,850.00 -> 1'850.00)."""
    return "".join(sorted(c for c in text if c.isdigit()))


# English words that are not words of the target language. If one is left in a translated line,
# part of the line was not translated ("il canone e payable ogni mese"). "payable" is correct French.
_EN = {"the", "is", "are", "which", "what", "when", "where", "who", "how", "with", "within", "payable"}
ENGLISH_ONLY = {"de": _EN, "fr": _EN - {"payable"}, "it": _EN}


def english_left(text, lang):
    words = set(re.findall(r"[^\W\d_]+", text.lower()))
    return sorted(words & ENGLISH_ONLY.get(lang, set()))


def verify_translation(doc, title, sentences, questions, lang=None):
    """List of problems found comparing a translated document with its English source. Empty = passes."""
    problems = []
    for i, line in enumerate(list(sentences) + list(questions), 1):
        left = english_left(line, lang)
        if left:
            problems.append(f"English left in line {i}: {left} in {line!r}")
    if doc["doc_id"] not in title:
        problems.append("doc id missing from title")
    if len(sentences) != len(doc["sentences"]):
        problems.append(f"sentence count {len(sentences)} != {len(doc['sentences'])}")
        return problems
    if len(questions) != len(doc["questions"]):
        problems.append(f"question count {len(questions)} != {len(doc['questions'])}")
    for i, (src, new) in enumerate(zip(doc["sentences"], sentences), 1):
        if digits(src["text"]) != digits(new):
            problems.append(f"[{i}] digits changed: {src['text']!r} -> {new!r}")
        if src["kind"] in ("company", "person") and src["value"] not in new:
            problems.append(f"[{i}] name {src['value']!r} missing: {new!r}")
        if new.strip() == src["text"].strip():
            problems.append(f"[{i}] left untranslated")
    for i, (src, new) in enumerate(zip(doc["questions"], questions), 1):
        if new.strip() == src["text"].strip():
            problems.append(f"question {i} left untranslated")
    return problems


# ---------- scoring ----------

THINK = re.compile(r"<think>.*?</think>", re.S)
_REFUSAL_KEYS = [r.lower().rstrip(".") for r in REFUSAL.values()]


def classify(output, gold_index):
    """Outcome of one model answer.

    answerable question  : correct | wrong_sentence | refused | no_citation
    unanswerable question: correct | made_up
    """
    text = THINK.sub("", output or "").strip()
    cited = re.search(r"\[(\d+)\]", text)
    refused = any(k in text.lower() for k in _REFUSAL_KEYS)
    if gold_index is None:
        return "correct" if (refused and not cited) else "made_up"
    if refused and not cited:
        return "refused"
    if not cited:
        return "no_citation"
    if refused:  # cites a sentence and also says it is not in the source
        return "wrong_sentence"
    return "correct" if int(cited.group(1)) == gold_index else "wrong_sentence"


def exact(output, gold):
    return THINK.sub("", output or "").strip() == gold.strip()
