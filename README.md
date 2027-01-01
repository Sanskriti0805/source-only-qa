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

## Result on real documents

The table above is on invented documents. The same two models, with no retraining, were then run
on 5,208 questions over real Wikipedia passages written by people (English SQuAD 2.0, German
GermanQuAD, French PIAF). **Most of the gain did not carry over.**

| | Untrained | Trained |
|---|---|---|
| Document has no answer: the model makes one up | 765/2604 = 29.4% | 525/2604 = 20.2% |
| Document has the answer: cites the right sentence | 1538/2604 = 59.1% | 2020/2604 = 77.6% |
| Same, counting any reply that contains the answer text | 1850/2604 = 71.0% | 2036/2604 = 78.2% |
| Document has the answer: refuses anyway | 406/2604 = 15.6% | 395/2604 = 15.2% |

Made-up answers fell 26.6 points on invented documents and 9.2 points on real ones. By language
it moved in different directions: English improved on both sides (made up 37.1% to 27.8%); French
makes up far less (33.1% to 12.8%) but refuses too often, so it finds the right sentence less
often than before (78.3% to 68.1%); German makes up slightly more (13.7% to 18.7%). Details and
the limits of this test are in [RESULTS.md](RESULTS.md).

## Retraining on real passages did not help

One more training run added 4,481 examples built from the training splits of the same three
public sets (no article, passage or question shared with the test). Measured on the same two test
files:

| Document has no answer: the model makes one up | Untrained | First training | Retrained |
|---|---|---|---|
| Real documents | 765/2604 = 29.4% | 525/2604 = 20.2% | 538/2604 = 20.7% |
| Invented documents | 207/632 = 32.8% | 40/632 = 6.3% | 76/632 = 12.0% |

On real documents the retrained model is the same as the first within noise (right sentence
77.6% both times) and it is worse on invented ones. It moved errors around by language instead of
removing them. The platform's recipe for the larger file was lighter (2 epochs, peak learning rate
3e-5, against 3 epochs and 1.5e-4), which is a likely cause but was not tested. The first adapter
stays the project's model; this was the one planned retraining run.

## Swiss law, in all four languages

The Swiss Code of Obligations is published article for article in German, French and Italian,
with an English translation. 120 of its articles, one question each per language, each asked
against its own article and against a nearby one that lacks the answer: 958 questions
(`swiss_law.py`). This is the only real-document test here that covers Italian.

| | Untrained | Trained |
|---|---|---|
| Article has the answer: cites the right sentence | 353/479 = 73.7% | 411/479 = 85.8% |
| Article has the answer: refuses anyway | 62/479 = 12.9% | 53/479 = 11.1% |
| Other article shown: makes an answer up | 20/479 = 4.2% | 5/479 = 1.0% |

Almost all of the gain is German (26.7% to 84.2% right sentence). In French and Italian the
trained model finds the answer less often than the untrained one (95.0% to 86.7%, 89.2% to
80.0%) because it refuses too much. Made-up answers are rare for both models here, mostly
because the other article is often on a different subject, which is an easy refusal.

The test also found a fault in the service: the model writes a plain apostrophe where French
and Italian law text has a typographic one, and the quote check would have marked 136 of 411
right answers as unverified. Fixed, with tests. Details and limits are in
[RESULTS.md](RESULTS.md). The questions were written by an AI assistant and checked by script,
not by a lawyer or a native speaker.

## Running it as a service

Everything above is a script run by hand. This part makes the first trained model something
other programs can call, measures how much it can take, and adds an alarm for the failure this
project already had once: weights that silently did not load.

```
                 ┌───────────── Kubernetes (kind) ─────────────┐
 question ─POST─>│ API x2 ── checks the request, builds the    │──> model server
                 │           trained prompt, checks the quote  │    (laptop GPU, batches
                 │ health check   every minute  ── /health     │     up to 16 questions)
                 │ answer check   every hour ── 60 questions   │
                 └─────────────────────────────────────────────┘
```

- **A model server that batches** ([`serve/model_server.py`](serve/model_server.py),
  [`serve/batcher.py`](serve/batcher.py)). Questions that arrive within 30 ms of each other share
  one GPU call. At most 16 may wait; one more is told "busy" at once.
- **An API that does not pass the model's reply on unchecked**
  ([`serve/gateway.py`](serve/gateway.py), [`serve/answer.py`](serve/answer.py)). A quoted
  sentence is compared with the document word for word (apostrophe and quotation-mark style
  aside), and the caller is given the document's own text. The caller gets `answer`,
  `not_in_source`, `unverified` (a sentence number, but not that sentence's text) or `unparsed`.
- **Two checks that run apart from the service** ([`serve/canary.py`](serve/canary.py)). Every
  minute: is `/health` green, and is the model server running the weights it is meant to (by
  file fingerprint)? Every hour: 60 fixed questions, alarm if any answer differs from the record.
- **A Helm chart** ([`deploy/helm/source-only-qa`](deploy/helm/source-only-qa)) and the steps to
  run it on a laptop ([`deploy/kind/README.md`](deploy/kind/README.md)).

### Load

N people asking at once, each sending the next question as soon as the last returns, for two
minutes per level, through the cluster ([`serve/loadtest.py`](serve/loadtest.py), raw output in
[`results/serve/`](results/serve/)). Questions are the invented-document test set. Someone told
"busy" waits one second and tries again, so the last column counts attempts, not people.

| People at once | Answers per second | Typical wait | Slow wait (95th percentile) | Attempts told "busy" |
|---|---|---|---|---|
| 10 | 3.6 | 2.7 s | 3.1 s | 0% |
| 50 | 4.7 | 6.6 s | 7.3 s | 78% |
| 200 | 4.5 | 7.2 s | 8.1 s | 97% |

- The limit is about 4.7 answers per second, roughly 17,000 an hour. It is the graphics card: a
  full batch of 16 takes about 3.4 seconds. More API copies cannot raise it.
- Past the limit nothing failed. Across both runs every reply was an answer or a "busy"; there
  were no timeouts, no errors and no restarts.
- The first run had a waiting line of 64 and the numbers were worse where it matters: at 200
  people the ones let in waited 18.3 s typically and 19.8 s at the 95th percentile, for the same
  4.4 answers per second. A long line does not add capacity, it only makes people wait longer
  before the same number get served. Cutting it to 16 brought the slow wait from 19.8 s to 8.1 s.

### Breaking it on purpose

| Drill | Health check (every minute) | Answer check (60 questions) | What callers got |
|---|---|---|---|
| Model server stopped | Alarm after 57 s | not run | "unavailable" (503) in 0.02 s |
| Untrained model running, reporting the trained weights' fingerprint | **Green** | Alarm: 31 of 60 answers changed, 23 s after it started | Answers, many of them wrong |
| The retrained weights loaded instead of the first | Alarm: names both fingerprints | Alarm: 9 of 60 changed, 25 s | Answers from the wrong model |
| Correct weights back | Green | Green: 0 of 60 changed | Answers |

The second drill is this project's first attempt, reproduced on purpose
(`--drill-report-adapter`). Every "is it up?" signal is green and the model is the wrong one.
Only asking it questions shows that. On its schedule the answer check would notice within the
hour; in the drill it was started by hand.

### What broke, and what was changed

- **One answer in about 300 depends on who else is in the batch.** The same question, asked
  alone and asked alongside 15 others, sometimes gets a different reply (padding changes the
  arithmetic slightly, and a borderline question tips over). Under load, 11 of 3,242 answers
  differed from the offline evaluation. So the accuracy tables above carry over to the service
  only to within about 0.3%.
- **That broke the answer check before it ever ran.** One of the first 60 check questions was
  such a borderline case, which would have been a false alarm. The check set is now built by
  asking 90 candidates three different ways and keeping only questions whose answer never
  changes; 11 of the 90 were dropped (half the candidates are picked to be borderline, so this
  is not the rate for ordinary questions).
- **The waiting line was too long** (above).

## Limits

State these whenever a number from this project is quoted.

- The training documents and the first test are template-generated, not real. The "unseen types"
  test is still synthetic. On real documents the trained model still makes up an answer about
  1 time in 5.
- In the real-document test, the German and French unanswerable questions are made by deleting the
  sentence that holds the answer, so some may still be answerable from the rest of the passage.
  Only the English set has questions written to be unanswerable. There is no Italian set.
- The German, French and Italian text is machine translation. It was spot-read with an AI
  assistant and not checked by a native speaker. The instruction and refusal wording in those
  languages was also AI-written.
- One model size. Two training runs, each done once; the second did not improve on the first.
- The translation check compares digits and names. It cannot tell whether a question was
  translated with a changed meaning.
- "Not in the source" means "no sentence states it". Some missing facts could be worked out from
  other sentences (a purchase date from the warranty end and the warranty length); the label is
  still "not in the source".
- The Swiss-law questions were written by an AI assistant and checked only mechanically; a
  sample of 20 was read by hand. 120 articles per language.
- The service was measured on one laptop with one graphics card, with the load generator on the
  same machine, once per level, on short invented documents. Real passages are longer and about
  four times slower in the offline runs. It is not hosted anywhere.
- The model server has no sign-in; it listens on the laptop only. Request counters are per API
  copy and there is no dashboard. The alarm is a failed job with an ALERT log line; the option to
  post it to a chat webhook was not exercised.
- The hourly answer check proves the answers have not changed. It says nothing about whether
  they were right to begin with; the tables above do that.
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

The retraining run used the same settings on 8,233 examples (`real_train.py` adds the real
passages; one more row is Adaption's). Its recipe: 2 epochs, peak learning rate 3e-5. Adaption's
score for it was 66.8%.

## Real-document test data

`real_sets.py` converts three public question sets into the numbered-sentence format. It keeps
passages of up to 30 sentences whose answer sits inside one sentence, and samples with a fixed seed.

- SQuAD 2.0 (Rajpurkar et al.), validation split, `rajpurkar/squad_v2` on Hugging Face, CC BY-SA 4.0
- GermanQuAD (deepset), test split, `deepset/germanquad` on Hugging Face, CC BY 4.0
- PIAF (Etalab), `AgentPublic/piaf` on Hugging Face, MIT. It has no test split, so 456 passages
  are held out for testing.
- Swiss Code of Obligations (SR 220), version in force from 1 October 2026, XML from
  `fedlex.data.admin.ch` in German, French, Italian and English. Swiss federal legislation and
  its official translations are not protected by copyright (Copyright Act, Art. 5), so the
  chosen articles and the test file are in `out/`. The English version has no legal force.

The passages come from Wikipedia. The answer files in `out/` quote single sentences from these
sets, under the licences above.

## What is not in this repository

- The three question sets and the test file built from them (`out/real_test.jsonl`, 9 MB,
  sha256 `8fefdb7e4cfdea5cee335317c059010397922ddde3a72f5ea1a00001b9859b08`). Download the parquet
  files into `downloads/real/squad_v2/`, `downloads/real/germanquad/` and `downloads/real/piaf/`
  and run `real_sets.py` to rebuild it.

- The second training file (`out/train_v2.csv`, `out/train_real.jsonl`). `real_train.py` rebuilds
  it from the same downloads.
- The base model. It is `Qwen/Qwen3.5-2B` on Hugging Face (Apache-2.0, 4.6 GB).
- The trained adapter. Adaption's plans page lists a commercial licence for model checkpoints only
  under its Enterprise plan, so the weights are not redistributed here.

## Run

Tests and data building need only Python 3.11+ and `pytest`. Evaluation needs `torch`,
`transformers`, `peft` and a GPU with about 5 GB free.

```
python -m pytest -q test_qa.py     # 15 tests (test_real_sets.py and test_real_train.py: 13 more, need pysbd)
python build.py                    # writes out/docs.jsonl and the files to translate
python -I assemble.py downloads/translated/source_only_docs_translated.jsonl --write   # build train and test
python -I evaluate.py --model models/Qwen3.5-2B --out out/answers_base.jsonl                             # untrained
python -I evaluate.py --model models/Qwen3.5-2B --adapter models/adapter --out out/answers_tuned.jsonl   # trained
python -I report.py out/answers_base.jsonl out/answers_tuned.jsonl

# real documents (needs pysbd and the three downloads)
python -I real_sets.py
python -I evaluate.py --model models/Qwen3.5-2B --test out/real_test.jsonl --out out/answers_real_base.jsonl --batch-size 6 --max-new-tokens 160
python -I evaluate.py --model models/Qwen3.5-2B --adapter models/adapter --test out/real_test.jsonl --out out/answers_real_tuned.jsonl --batch-size 6 --max-new-tokens 160
python -I report.py --test out/real_test.jsonl out/answers_real_base.jsonl out/answers_real_tuned.jsonl

# second training file (invented plus real passages); refuses to write if anything overlaps the test
python -I real_train.py

# Swiss law (needs pysbd and the four files named in swiss_law.py); the questions are in out/
python -I swiss_law.py build
python -I evaluate.py --model models/Qwen3.5-2B --adapter models/adapter --test out/swiss_or_test.jsonl --out out/answers_swiss_or_tuned.jsonl --batch-size 6 --max-new-tokens 200
python -I report.py --test out/swiss_or_test.jsonl out/answers_swiss_or_base.jsonl out/answers_swiss_or_tuned.jsonl

# the service: 74 tests, no GPU needed (fastapi, httpx, requests); then deploy/kind/README.md
python -m pytest -q serve
```

The whole suite is 121 tests: `python -m pytest -q`.

Built by me, with the help of Claude Code as the main agent.
