"""The two ends of one question: check what came in, and read what the model said.

The model is asked in exactly the format it was trained and measured on (`qa.build_prompt`).
Its reply is not passed on as it is. A quoted sentence is compared with the document, character
for character, and anything that is neither a faithful quote nor the refusal is labelled so the
caller never has to guess:

    answer         [n] plus sentence n of the document (apostrophe and quote style aside)
    not_in_source  the refusal, with no sentence cited
    unverified     a sentence number, but the text is not that sentence (or there is no such number)
    unparsed       neither a sentence number nor the refusal
"""
import re

import qa

MAX_SENTENCES = 40
MAX_CHARS = 20000          # whole request; far above anything the model was measured on

_CITED = re.compile(r"^\[(\d+)\]\s*(.*)$", re.S)
_REFUSALS = {r.lower().rstrip(".") for r in qa.REFUSAL.values()}


_SAME = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"',
                       "\u00ab": '"', "\u00bb": '"', "\u00a0": " ", "\u202f": " "})


def _loose(text):
    """Text with typographic apostrophes, quotation marks and spaces made plain.

    The model often writes ' where the document has a typographic apostrophe. That is the same
    sentence, so it is accepted, and the caller is given the document's own text, not the model's.
    """
    return re.sub(r"\s+", " ", text.translate(_SAME)).strip()


class BadRequest(ValueError):
    pass


def check_request(body):
    """Return the prompt for a request, or raise BadRequest saying what is wrong with it."""
    if not isinstance(body, dict):
        raise BadRequest("the request must be a JSON object")
    lang, title, sentences, question = (body.get(k) for k in ("lang", "title", "sentences", "question"))
    if lang not in qa.LANGS:
        raise BadRequest(f"lang must be one of {', '.join(qa.LANGS)}")
    if not isinstance(title, str):
        raise BadRequest("title must be text")
    if not isinstance(question, str) or not question.strip():
        raise BadRequest("question must not be empty")
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= MAX_SENTENCES:
        raise BadRequest(f"sentences must be a list of 1 to {MAX_SENTENCES} sentences")
    for s in sentences:
        if not isinstance(s, str) or not s.strip() or "\n" in s:
            raise BadRequest("sentences must each be one non-empty line of text")
    if len(title) + len(question) + sum(len(s) for s in sentences) > MAX_CHARS:
        raise BadRequest(f"the request is too long (over {MAX_CHARS} characters)")
    return qa.build_prompt(lang, title, sentences, question)


def interpret(output, sentences):
    text = qa.THINK.sub("", output or "").strip()
    cited = _CITED.match(text)
    refused = any(r in text.lower() for r in _REFUSALS)
    if cited:
        n, quote = int(cited.group(1)), cited.group(2).strip()
        if not refused and 1 <= n <= len(sentences) and _loose(quote) == _loose(sentences[n - 1]):
            return {"status": "answer", "sentence": n, "quote": sentences[n - 1].strip()}
        return {"status": "unverified", "sentence": n, "quote": quote}
    if refused and not re.search(r"\[\d+\]", text):
        return {"status": "not_in_source", "sentence": None, "quote": None}
    if refused:                       # a sentence number somewhere after the refusal
        return {"status": "unverified", "sentence": None, "quote": None}
    return {"status": "unparsed", "sentence": None, "quote": None}
