# Source-only QA

A small model that answers a question **only from the document it is given**. If a sentence in the
document states the answer, it replies with that sentence and its number. If not, it replies
"Not in the source." Languages: English, German, French, Italian.

Base model: Qwen3.5 2B. Fine-tuned with a LoRA adapter on [Adaption](https://adaptionlabs.ai)'s
AutoScientist. Measured on a laptop GPU (RTX 4060, 8 GB).

## Result

The untrained and the trained model answered the same 1,264 test questions with the same
instruction. No test question appears in the training data.

| | Untrained | Trained |
|---|---|---|
| Document has no answer: the model makes one up | 207/632 = 32.8% | 40/632 = 6.3% |
| Same, on document types never seen in training | 140/320 = 43.8% | 35/320 = 10.9% |
| Same, on near-miss questions | 145/316 = 45.9% | 25/316 = 7.9% |
| Document has the answer: cites the right sentence | 561/632 = 88.8% | 623/632 = 98.6% |
| Same, forgiving a missing sentence number | 608/632 = 96.2% | 623/632 = 98.6% |

The gain is in refusing. Most of the "right sentence" gain is formatting: the untrained model
usually quoted the right sentence but left off its number. Full tables, per language and per
question kind, are in [RESULTS.md](RESULTS.md), along with a first attempt that was invalid and why.

## Limits

State these whenever a number from this project is quoted.

- The documents are template-generated, not real. The "unseen types" test is the harder one, and
  it is still synthetic.
- The German, French and Italian text is machine translation. It was spot-read with an AI
  assistant and not checked by a native speaker. The instruction and refusal wording in those
  languages was also AI-written.
- One training run, one model size.
- The translation check compares digits and names. It cannot tell whether a question was
  translated with a changed meaning.
- "Not in the source" means "no sentence states it". Some missing facts could be worked out from
  other sentences (a purchase date from the warranty end and the warranty length); the label is
  still "not in the source".
- Extractive answering with citations and refusal is an established technique. This is an
  engineering exercise with a measurement, not new research.

## What the model sees

```
Answer the question using only the document below. If a sentence in the document states the
answer, reply with that one sentence, copied exactly, including its number in square brackets.
If the document does not state the answer, reply exactly: Not in the source.

Rental agreement (ref. D0001)
[1] The tenant pays a security deposit of CHF 16,000.00.
[2] The monthly rent is CHF 6,850.00.
...

Question: Which party is the landlord?
```

Expected answer here: `Not in the source.` (the document names the tenant, not the landlord).

## How the data is made

1. `templates.py`: ten document types (rental, employment, invoice, purchase order, insurance,
   IT service agreement, shipping notice, project memo, loan, warranty). Each has 10 to 12 facts,
   each fact with two sentence wordings and two question wordings. Company and person names are
   invented.
2. `build.py`: 320 English documents with random values. Each keeps 5 to 7 of its facts and gets
   four questions: two answerable, one "near miss" (its own fact is missing but a look-alike is
   present, such as the tenant when the landlord is asked for) and one plainly absent.
   Labels are correct by construction, and tests check it.
3. Adaption **Translate** turns each document and its questions into German, French and Italian.
4. `assemble.py`: every translated document is checked against its English source (same number of
   numbered sentences, same digits in each sentence, company and person names intact, document id
   present, no English word left in). A document that fails any check is dropped: 934 of 960
   passed (`out/verify_report.md`). The expected answers are then rebuilt from the translated
   document, so the quoted sentence always matches it character for character.

Splits: 240 training documents from eight document types; 40 test documents of those same types
with new values; 40 test documents of two types (loan, warranty) that never appear in training.
That gives 3,752 training examples and 1,264 test examples.

## How it is scored (`qa.classify`)

- Answerable question: correct only if the answer cites the right sentence number.
- Unanswerable question: correct only if the answer is the refusal with no sentence cited.
  Anything else counts as a made-up answer.
- Both models get the same prompt, the same chat template, thinking switched off and greedy
  decoding. The only difference is the adapter.

## Training

Adaption AutoScientist, instruction tuning, no rows added by the platform's augmentation step.
(Finalising the upload required adding one general-purpose row from Adaption's pool, so 1 training
row of 3,753 is not from this project.) The recipe AutoScientist kept: LoRA rank 16, alpha 32,
3 epochs, learning rate 1.5e-4, cosine schedule. Adaption's own score for the run was a 64.2% win
rate against the untrained model on its internal evaluation; the table above is the measurement
made here, on a test file fixed before training started.

## What is not in this repository

- The base model. It is `Qwen/Qwen3.5-2B` on Hugging Face (Apache-2.0, 4.6 GB).
- The trained adapter. Adaption's plans page lists a commercial licence for model checkpoints only
  under its Enterprise plan, so the weights are not redistributed here.

## Run

Tests and data building need only Python 3.11+ and `pytest`. Evaluation needs `torch`,
`transformers`, `peft` and a GPU with about 5 GB free.

```
python -m pytest -q test_qa.py     # 15 tests
python build.py                    # writes out/docs.jsonl and the files to translate
python -I assemble.py downloads/translated/source_only_docs_translated.jsonl --write   # build train and test
python -I evaluate.py --model models/Qwen3.5-2B --out out/answers_base.jsonl                             # untrained
python -I evaluate.py --model models/Qwen3.5-2B --adapter models/adapter --out out/answers_tuned.jsonl   # trained
python -I report.py out/answers_base.jsonl out/answers_tuned.jsonl
```

Built by me, with the help of Claude Code as the main agent.
