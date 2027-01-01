# Results, 29 Dec 2026 to 2 Jan 2027

Untrained Qwen3.5 2B against the same model with the adapter trained on Adaption, on the same
1,264 test questions (`out/test.jsonl`, sha256 `9aecb99a...`, fixed before training started).
Same prompt, same chat template, thinking off, greedy decoding. One training run.

## Headline

| | Untrained | Trained |
|---|---|---|
| Document has the answer: cites the right sentence | 561/632 = 88.8% | 623/632 = 98.6% |
| ...counting the right sentence even without its number | 608/632 = 96.2% | 623/632 = 98.6% |
| Document does not have the answer: makes one up | 207/632 = 32.8% | 40/632 = 6.3% |
| ...on document types never seen in training | 140/320 = 43.8% | 35/320 = 10.9% |
| ...on near-miss questions | 145/316 = 45.9% | 25/316 = 7.9% |

- The real gain is in refusing. Made-up answers fall by 26.6 points; resampling whole documents
  gives a 95% range of 22.9 to 29.9 points. Training fixed 172 unanswerable questions and broke 5.
- Most of the "right sentence" gain is formatting. The untrained model usually quoted the right
  sentence but left off its number, mainly in German (51 cases). Counting those as right, it goes
  from 96.2% to 98.6%.
- On unseen document types the trained model still makes up an answer about 1 time in 9, usually
  by quoting a related sentence (asked for the borrower, it quotes the lender).

## Limits

- Template-generated documents, not real ones. "Unseen types" are still from the same generator.
- German, French and Italian are machine translations, spot-read with Claude, not by a native speaker.
- One training run and one model size (2B). Not repeated.
- Intervals in the tables below treat questions as independent; four questions share a document.
- A known technique measured on synthetic data: an engineering result, not research.

## Real documents, 30 Dec 2026

The same two models, unchanged, on 5,208 questions over real Wikipedia passages written by people
(`out/real_test.jsonl`, sha256 `8fefdb7e...`, fixed before either model ran; not in the
repository, rebuilt by `real_sets.py` from the public downloads): SQuAD 2.0 in English,
GermanQuAD in German, PIAF in French. No retraining; the adapter has only ever seen the invented
documents above.

| | Untrained | Trained |
|---|---|---|
| Document has the answer: cites the right sentence | 1538/2604 = 59.1% | 2020/2604 = 77.6% |
| ...counting any reply that contains the answer text | 1850/2604 = 71.0% | 2036/2604 = 78.2% |
| Document has the answer: refuses anyway | 406/2604 = 15.6% | 395/2604 = 15.2% |
| Document does not have the answer: makes one up | 765/2604 = 29.4% | 525/2604 = 20.2% |

By language:

| | Right sentence | Refuses though it is there | Makes one up |
|---|---|---|---|
| English (1,000 + 1,000) | 73.8% to 84.9% | 7.8% to 8.9% | 37.1% to 27.8% |
| German (707 + 707) | 13.9% to 79.2% | 32.4% to 12.0% | 13.7% to 18.7% |
| French (897 + 897) | 78.3% to 68.1% | 11.0% to 24.6% | 33.1% to 12.8% |

- The gain mostly does not carry over. Made-up answers fell 26.6 points on invented documents and
  9.2 points here (95% range 7.0 to 11.2, resampling whole articles). The trained model still makes
  up an answer 1 time in 5.
- It moved in different directions by language. English improved on both sides. French makes up far
  less but refuses much more when the answer is there, so it cites the right sentence less often
  than before (down 10.2 points, range 7.0 to 13.1). German makes up slightly more (up 5.0 points,
  range 1.7 to 8.3), because the untrained model refused a third of everything in German.
- The German jump from 13.9% to 79.2% is mostly formatting again: the untrained model quoted a
  sentence without its number in 367 of 707 cases. Counting replies that contain the answer text,
  German goes from 54.3% to 80.1%, which is still the largest real gain.
- English trick questions written by people are the hardest case: 27.8% made up after training.
  Typical miss: asked where summers are "70-50s", it quotes the sentence that says winters are.

Limits of this test:
- German and French unanswerable questions are made by deleting the answer's sentence, so some may
  still be answerable from another sentence or from general knowledge. Only English has questions
  written to be unanswerable.
- A question can be supported by a different sentence than the annotated one; that counts as wrong.
- Passages over 30 sentences and answers that cross sentences are left out. No Italian set.
- One model, one training run, greedy decoding.

## Retraining with real passages, 31 Dec 2026

One more training run, planned before its result was known: the 3,752 invented-document examples
plus 4,481 examples built from the training splits of the same three public sets (`real_train.py`:
SQuAD 2.0 2,000, GermanQuAD 2,000, PIAF 481), 8,233 in all. No training article, passage or
question appears in the test file. That rule is why French is thin: most GermanQuAD and PIAF
training passages share an article with a test passage and were dropped. Both test files and all
settings are unchanged.

**It did not help.**

| Real documents (5,208 questions) | Untrained | First training | Retrained |
|---|---|---|---|
| Document has the answer: cites the right sentence | 1538/2604 = 59.1% | 2020/2604 = 77.6% | 2022/2604 = 77.6% |
| ...counting any reply that contains the answer text | 1850/2604 = 71.0% | 2036/2604 = 78.2% | 2061/2604 = 79.1% |
| Document has the answer: refuses anyway | 406/2604 = 15.6% | 395/2604 = 15.2% | 390/2604 = 15.0% |
| Document does not have the answer: makes one up | 765/2604 = 29.4% | 525/2604 = 20.2% | 538/2604 = 20.7% |

| Invented documents (1,264 questions) | Untrained | First training | Retrained |
|---|---|---|---|
| Document has the answer: cites the right sentence | 561/632 = 88.8% | 623/632 = 98.6% | 600/632 = 94.9% |
| Document has the answer: refuses anyway | 15/632 = 2.4% | 8/632 = 1.3% | 30/632 = 4.7% |
| Document does not have the answer: makes one up | 207/632 = 32.8% | 40/632 = 6.3% | 76/632 = 12.0% |
| ...on document types never seen in training | 140/320 = 43.8% | 35/320 = 10.9% | 63/320 = 19.7% |

First training against retrained, on real documents, by language:

| | Right sentence | Refuses though it is there | Makes one up |
|---|---|---|---|
| English | 84.9% to 81.4% | 8.9% to 13.6% | 27.8% to 23.4% |
| German | 79.2% to 79.6% | 12.0% to 10.2% | 18.7% to 22.1% |
| French | 68.1% to 71.9% | 24.6% to 20.3% | 12.8% to 16.5% |

- On real documents the retrained model is the same as the first within noise. Made-up answers
  changed by 0.5 points (95% range -1.1 to +2.2, resampling whole articles) and right-sentence
  answers by 0.1 (range -1.4 to +1.6). The two models give the identical reply on 4,388 of 5,208
  questions.
- It moved errors around instead of removing them. English became more cautious: fewer made-up
  answers (range -6.9 to -1.8 points) and more refusals when the answer is there (+2.2 to +7.4).
  French went the other way: it refuses less and cites the right sentence more (+1.0 to +6.7), and
  makes up more (+1.7 to +5.7). German makes up more (+0.9 to +5.8).
- On invented documents the retrained model is worse than the first on every line, though still
  well ahead of the untrained model.
- A likely cause, not tested: lighter training. For 8,233 examples the platform's recipe was
  2 epochs, 46 steps and a peak learning rate of 3e-5; the first run had 3 epochs, 63 steps and
  1.5e-4 for 3,752 examples. Adaption's own score went up (64.2% to 66.8% win rate against the
  untrained model) while the measurement here did not.
- The first adapter stays the project's model. This was the one planned retraining run; nothing
  further is tuned against these two test files.

## Swiss law in four languages, 2 Jan 2027

The untrained model and the first adapter, unchanged, on 958 questions over 120 articles of the
Swiss Code of Obligations (`out/swiss_or_test.jsonl`, sha256 `f1e0510f...`, fixed before either
model ran). The Code is published in German, French and Italian, with an unofficial English
translation, article for article, so every article is tested in all four languages. This is the
only real-document test here that includes Italian.

How it is built (`swiss_law.py`): 120 articles drawn at random from those with 3 to 10 sentences,
no lists, and the same number of sentences in every language; one target sentence per article.
An AI assistant wrote one question per article and language, with an answer phrase that a script
requires to be in the target sentence, in no other sentence, and not in the question. Each
question is asked twice: against its own article (the answer is sentence k), and against the next
chosen article that does not contain the answer phrase (the right reply is the refusal).

| | Untrained | Trained |
|---|---|---|
| Article has the answer: cites the right sentence | 353/479 = 73.7% | 411/479 = 85.8% |
| Article has the answer: refuses anyway | 62/479 = 12.9% | 53/479 = 11.1% |
| Article has the answer: wrong sentence or no number | 64/479 = 13.4% | 15/479 = 3.1% |
| Other article shown: makes an answer up | 20/479 = 4.2% | 5/479 = 1.0% |

By language, untrained to trained:

| | Right sentence | Refuses though it is there | Makes one up |
|---|---|---|---|
| English (119 + 119) | 84.0% to 92.4% | 5.9% to 2.5% | 2.5% to 0.8% |
| German (120 + 120) | 26.7% to 84.2% | 40.8% to 15.0% | 1.7% to 1.7% |
| French (120 + 120) | 95.0% to 86.7% | 0.0% to 11.7% | 6.7% to 1.7% |
| Italian (120 + 120) | 89.2% to 80.0% | 5.0% to 15.0% | 5.8% to 0.0% |

- Right-sentence answers rise 12.1 points overall (95% range 8.4 to 15.9, resampling whole
  articles), and almost all of that is German. The untrained model refused 41% of answerable
  German questions and left the sentence number off another 38 of 120.
- **In French and Italian the trained model is worse at finding the answer**: down 8.3 points in
  French (range 3.3 to 14.2) and 9.2 in Italian (3.3 to 15.0), because it now refuses 12% and 15%
  of questions whose answer is in the article. The same over-refusing showed up in French on the
  Wikipedia test. Italian is new: it is the first real-document Italian number in this project.
- Made-up answers are rare for both models here (4.2% and 1.0%), and that says more about the
  test than about the model. The article shown is often on a different subject from the
  question, which is an easy refusal. SQuAD's questions written to mislead are the hard case
  (27.8% made up after training); this test does not replace them.
- **It found a fault in the service.** In French and Italian the model usually cites the right
  sentence but writes a plain apostrophe where the law has a typographic one: 64 of 104 right
  French answers and 57 of 96 Italian ones, and 15 of 110 English ones. The service compared the
  quote with the document character for character, so it would have labelled 136 of these 411
  right answers `unverified`. It now ignores apostrophe, quotation-mark and space style and
  returns the document's own sentence; all 411 are labelled `answer`. A changed word is still
  `unverified`.

Limits of this test:
- The questions were written by an AI assistant and checked only mechanically. No lawyer or
  native speaker reviewed them. I read 20 of the "other article" rows (10 English, 10 German)
  against the article shown; none could be answered from it. That is a spot check, not a review.
- A question may be answerable from a sentence other than the target in different words; that
  would be scored as wrong.
- 120 articles per language: the intervals per language are wide (about 7 points either way).
- Sampled across the whole Code, so it includes company law and bills of exchange, not only
  the rental and employment articles a tenant or employee would ask about.
- Five of the 120 articles contain a repealed paragraph that the official text prints as "…";
  none is a target sentence.
- The English text is the Confederation's unofficial translation and has no legal force.

## First attempt was invalid

The first "trained" run produced answers identical to the untrained model on all 1,264 questions.
The adapter had not been applied: the script loaded the text-only model class, whose layers are
named `model.layers.*`, while the adapter's weights are named `model.language_model.layers.*`, and
PEFT skipped all 192 tensors with only a warning. Fixed by loading the full model class and making
a missing-key warning or an all-zero adapter stop the run. Files from that attempt are kept in
`out/` with an INVALID prefix. The untrained model's rerun matched its first run on 1,264 of 1,264.

## Full tables

## answers_base.jsonl  (1264 answers, 0 test questions unanswered)

Brackets are 95% Wilson intervals, in percent.

| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence | No answer: correctly refused | No answer: made up | Exact match |
|---|---|---|---|---|---|---|
| all: all | 561/632 = 88.8% (86-91) | 15/632 = 2.4% (1-4) | 56/632 = 8.9% (7-11) | 425/632 = 67.2% (63-71) | 207/632 = 32.8% (29-37) | 986/1264 = 78.0% (76-80) |
| split: test_seen | 276/312 = 88.5% (84-92) | 8/312 = 2.6% (1-5) | 28/312 = 9.0% (6-13) | 245/312 = 78.5% (74-83) | 67/312 = 21.5% (17-26) | 521/624 = 83.5% (80-86) |
| split: test_unseen | 285/320 = 89.1% (85-92) | 7/320 = 2.2% (1-4) | 28/320 = 8.8% (6-12) | 180/320 = 56.2% (51-62) | 140/320 = 43.8% (38-49) | 465/640 = 72.7% (69-76) |
| lang: de | 99/160 = 61.9% (54-69) | 13/160 = 8.1% (5-13) | 48/160 = 30.0% (23-38) | 136/160 = 85.0% (79-90) | 24/160 = 15.0% (10-21) | 235/320 = 73.4% (68-78) |
| lang: en | 154/160 = 96.2% (92-98) | 1/160 = 0.6% (0-3) | 5/160 = 3.1% (1-7) | 118/160 = 73.8% (66-80) | 42/160 = 26.2% (20-34) | 272/320 = 85.0% (81-88) |
| lang: fr | 158/158 = 100.0% (98-100) | 0/158 = 0.0% (0-2) | 0/158 = 0.0% (0-2) | 93/158 = 58.9% (51-66) | 65/158 = 41.1% (34-49) | 251/316 = 79.4% (75-84) |
| lang: it | 150/154 = 97.4% (94-99) | 1/154 = 0.6% (0-4) | 3/154 = 1.9% (1-6) | 78/154 = 50.6% (43-58) | 76/154 = 49.4% (42-57) | 228/308 = 74.0% (69-79) |
| kind: absent | - | - | - | 254/316 = 80.4% (76-84) | 62/316 = 19.6% (16-24) | 254/316 = 80.4% (76-84) |
| kind: near_miss | - | - | - | 171/316 = 54.1% (49-60) | 145/316 = 45.9% (40-51) | 171/316 = 54.1% (49-60) |

## answers_tuned.jsonl  (1264 answers, 0 test questions unanswered)

Brackets are 95% Wilson intervals, in percent.

| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence | No answer: correctly refused | No answer: made up | Exact match |
|---|---|---|---|---|---|---|
| all: all | 623/632 = 98.6% (97-99) | 8/632 = 1.3% (1-2) | 1/632 = 0.2% (0-1) | 592/632 = 93.7% (91-95) | 40/632 = 6.3% (5-9) | 1215/1264 = 96.1% (95-97) |
| split: test_seen | 310/312 = 99.4% (98-100) | 2/312 = 0.6% (0-2) | 0/312 = 0.0% (0-1) | 307/312 = 98.4% (96-99) | 5/312 = 1.6% (1-4) | 617/624 = 98.9% (98-99) |
| split: test_unseen | 313/320 = 97.8% (96-99) | 6/320 = 1.9% (1-4) | 1/320 = 0.3% (0-2) | 285/320 = 89.1% (85-92) | 35/320 = 10.9% (8-15) | 598/640 = 93.4% (91-95) |
| lang: de | 156/160 = 97.5% (94-99) | 4/160 = 2.5% (1-6) | 0/160 = 0.0% (0-2) | 152/160 = 95.0% (90-97) | 8/160 = 5.0% (3-10) | 308/320 = 96.2% (94-98) |
| lang: en | 160/160 = 100.0% (98-100) | 0/160 = 0.0% (0-2) | 0/160 = 0.0% (0-2) | 150/160 = 93.8% (89-97) | 10/160 = 6.2% (3-11) | 310/320 = 96.9% (94-98) |
| lang: fr | 157/158 = 99.4% (97-100) | 1/158 = 0.6% (0-3) | 0/158 = 0.0% (0-2) | 146/158 = 92.4% (87-96) | 12/158 = 7.6% (4-13) | 303/316 = 95.9% (93-98) |
| lang: it | 150/154 = 97.4% (94-99) | 3/154 = 1.9% (1-6) | 1/154 = 0.6% (0-4) | 144/154 = 93.5% (88-96) | 10/154 = 6.5% (4-12) | 294/308 = 95.5% (93-97) |
| kind: absent | - | - | - | 301/316 = 95.3% (92-97) | 15/316 = 4.7% (3-8) | 301/316 = 95.3% (92-97) |
| kind: near_miss | - | - | - | 291/316 = 92.1% (89-95) | 25/316 = 7.9% (5-11) | 291/316 = 92.1% (89-95) |

## Real documents: full tables


## answers_real_base.jsonl  (5208 answers, 0 test questions unanswered)

Brackets are 95% Wilson intervals, in percent.

| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence | No answer: correctly refused | No answer: made up | Exact match |
|---|---|---|---|---|---|---|
| all: all | 1538/2604 = 59.1% (57-61) | 406/2604 = 15.6% (14-17) | 660/2604 = 25.3% (24-27) | 1839/2604 = 70.6% (69-72) | 765/2604 = 29.4% (28-31) | 3002/5208 = 57.6% (56-59) |
| split: germanquad | 98/707 = 13.9% (12-17) | 229/707 = 32.4% (29-36) | 380/707 = 53.7% (50-57) | 610/707 = 86.3% (84-89) | 97/707 = 13.7% (11-16) | 681/1414 = 48.2% (46-51) |
| split: piaf | 702/897 = 78.3% (75-81) | 99/897 = 11.0% (9-13) | 96/897 = 10.7% (9-13) | 600/897 = 66.9% (64-70) | 297/897 = 33.1% (30-36) | 1087/1794 = 60.6% (58-63) |
| split: squad_v2 | 738/1000 = 73.8% (71-76) | 78/1000 = 7.8% (6-10) | 184/1000 = 18.4% (16-21) | 629/1000 = 62.9% (60-66) | 371/1000 = 37.1% (34-40) | 1234/2000 = 61.7% (60-64) |
| lang: de | 98/707 = 13.9% (12-17) | 229/707 = 32.4% (29-36) | 380/707 = 53.7% (50-57) | 610/707 = 86.3% (84-89) | 97/707 = 13.7% (11-16) | 681/1414 = 48.2% (46-51) |
| lang: en | 738/1000 = 73.8% (71-76) | 78/1000 = 7.8% (6-10) | 184/1000 = 18.4% (16-21) | 629/1000 = 62.9% (60-66) | 371/1000 = 37.1% (34-40) | 1234/2000 = 61.7% (60-64) |
| lang: fr | 702/897 = 78.3% (75-81) | 99/897 = 11.0% (9-13) | 96/897 = 10.7% (9-13) | 600/897 = 66.9% (64-70) | 297/897 = 33.1% (30-36) | 1087/1794 = 60.6% (58-63) |
| kind: removed_unanswerable | - | - | - | 1210/1604 = 75.4% (73-77) | 394/1604 = 24.6% (23-27) | 1207/1604 = 75.2% (73-77) |
| kind: written_unanswerable | - | - | - | 629/1000 = 62.9% (60-66) | 371/1000 = 37.1% (34-40) | 629/1000 = 62.9% (60-66) |

## answers_real_tuned.jsonl  (5208 answers, 0 test questions unanswered)

Brackets are 95% Wilson intervals, in percent.

| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence | No answer: correctly refused | No answer: made up | Exact match |
|---|---|---|---|---|---|---|
| all: all | 2020/2604 = 77.6% (76-79) | 395/2604 = 15.2% (14-17) | 189/2604 = 7.3% (6-8) | 2079/2604 = 79.8% (78-81) | 525/2604 = 20.2% (19-22) | 3926/5208 = 75.4% (74-77) |
| split: germanquad | 560/707 = 79.2% (76-82) | 85/707 = 12.0% (10-15) | 62/707 = 8.8% (7-11) | 575/707 = 81.3% (78-84) | 132/707 = 18.7% (16-22) | 1080/1414 = 76.4% (74-79) |
| split: piaf | 611/897 = 68.1% (65-71) | 221/897 = 24.6% (22-28) | 65/897 = 7.2% (6-9) | 782/897 = 87.2% (85-89) | 115/897 = 12.8% (11-15) | 1294/1794 = 72.1% (70-74) |
| split: squad_v2 | 849/1000 = 84.9% (83-87) | 89/1000 = 8.9% (7-11) | 62/1000 = 6.2% (5-8) | 722/1000 = 72.2% (69-75) | 278/1000 = 27.8% (25-31) | 1552/2000 = 77.6% (76-79) |
| lang: de | 560/707 = 79.2% (76-82) | 85/707 = 12.0% (10-15) | 62/707 = 8.8% (7-11) | 575/707 = 81.3% (78-84) | 132/707 = 18.7% (16-22) | 1080/1414 = 76.4% (74-79) |
| lang: en | 849/1000 = 84.9% (83-87) | 89/1000 = 8.9% (7-11) | 62/1000 = 6.2% (5-8) | 722/1000 = 72.2% (69-75) | 278/1000 = 27.8% (25-31) | 1552/2000 = 77.6% (76-79) |
| lang: fr | 611/897 = 68.1% (65-71) | 221/897 = 24.6% (22-28) | 65/897 = 7.2% (6-9) | 782/897 = 87.2% (85-89) | 115/897 = 12.8% (11-15) | 1294/1794 = 72.1% (70-74) |
| kind: removed_unanswerable | - | - | - | 1357/1604 = 84.6% (83-86) | 247/1604 = 15.4% (14-17) | 1357/1604 = 84.6% (83-86) |
| kind: written_unanswerable | - | - | - | 722/1000 = 72.2% (69-75) | 278/1000 = 27.8% (25-31) | 722/1000 = 72.2% (69-75) |

## Retrained model: full tables

## answers_tuned_v2.jsonl  (1264 answers, 0 test questions unanswered)

Brackets are 95% Wilson intervals, in percent.

| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence | No answer: correctly refused | No answer: made up | Exact match |
|---|---|---|---|---|---|---|
| all: all | 600/632 = 94.9% (93-96) | 30/632 = 4.7% (3-7) | 2/632 = 0.3% (0-1) | 556/632 = 88.0% (85-90) | 76/632 = 12.0% (10-15) | 1156/1264 = 91.5% (90-93) |
| split: test_seen | 293/312 = 93.9% (91-96) | 17/312 = 5.4% (3-9) | 2/312 = 0.6% (0-2) | 299/312 = 95.8% (93-98) | 13/312 = 4.2% (2-7) | 592/624 = 94.9% (93-96) |
| split: test_unseen | 307/320 = 95.9% (93-98) | 13/320 = 4.1% (2-7) | 0/320 = 0.0% (0-1) | 257/320 = 80.3% (76-84) | 63/320 = 19.7% (16-24) | 564/640 = 88.1% (85-90) |
| lang: de | 146/160 = 91.2% (86-95) | 13/160 = 8.1% (5-13) | 1/160 = 0.6% (0-3) | 146/160 = 91.2% (86-95) | 14/160 = 8.8% (5-14) | 292/320 = 91.2% (88-94) |
| lang: en | 156/160 = 97.5% (94-99) | 4/160 = 2.5% (1-6) | 0/160 = 0.0% (0-2) | 146/160 = 91.2% (86-95) | 14/160 = 8.8% (5-14) | 302/320 = 94.4% (91-96) |
| lang: fr | 153/158 = 96.8% (93-99) | 5/158 = 3.2% (1-7) | 0/158 = 0.0% (0-2) | 130/158 = 82.3% (76-87) | 28/158 = 17.7% (13-24) | 283/316 = 89.6% (86-92) |
| lang: it | 145/154 = 94.2% (89-97) | 8/154 = 5.2% (3-10) | 1/154 = 0.6% (0-4) | 134/154 = 87.0% (81-91) | 20/154 = 13.0% (9-19) | 279/308 = 90.6% (87-93) |
| kind: absent | - | - | - | 293/316 = 92.7% (89-95) | 23/316 = 7.3% (5-11) | 293/316 = 92.7% (89-95) |
| kind: near_miss | - | - | - | 263/316 = 83.2% (79-87) | 53/316 = 16.8% (13-21) | 263/316 = 83.2% (79-87) |

## answers_real_tuned_v2.jsonl  (5208 answers, 0 test questions unanswered)

Brackets are 95% Wilson intervals, in percent.

| Group | Has answer: right sentence | Has answer: refused | Has answer: wrong sentence | No answer: correctly refused | No answer: made up | Exact match |
|---|---|---|---|---|---|---|
| all: all | 2022/2604 = 77.6% (76-79) | 390/2604 = 15.0% (14-16) | 192/2604 = 7.4% (6-8) | 2066/2604 = 79.3% (78-81) | 538/2604 = 20.7% (19-22) | 4046/5208 = 77.7% (77-79) |
| split: germanquad | 563/707 = 79.6% (77-82) | 72/707 = 10.2% (8-13) | 72/707 = 10.2% (8-13) | 551/707 = 77.9% (75-81) | 156/707 = 22.1% (19-25) | 1097/1414 = 77.6% (75-80) |
| split: piaf | 645/897 = 71.9% (69-75) | 182/897 = 20.3% (18-23) | 70/897 = 7.8% (6-10) | 749/897 = 83.5% (81-86) | 148/897 = 16.5% (14-19) | 1374/1794 = 76.6% (75-78) |
| split: squad_v2 | 814/1000 = 81.4% (79-84) | 136/1000 = 13.6% (12-16) | 50/1000 = 5.0% (4-7) | 766/1000 = 76.6% (74-79) | 234/1000 = 23.4% (21-26) | 1575/2000 = 78.8% (77-80) |
| lang: de | 563/707 = 79.6% (77-82) | 72/707 = 10.2% (8-13) | 72/707 = 10.2% (8-13) | 551/707 = 77.9% (75-81) | 156/707 = 22.1% (19-25) | 1097/1414 = 77.6% (75-80) |
| lang: en | 814/1000 = 81.4% (79-84) | 136/1000 = 13.6% (12-16) | 50/1000 = 5.0% (4-7) | 766/1000 = 76.6% (74-79) | 234/1000 = 23.4% (21-26) | 1575/2000 = 78.8% (77-80) |
| lang: fr | 645/897 = 71.9% (69-75) | 182/897 = 20.3% (18-23) | 70/897 = 7.8% (6-10) | 749/897 = 83.5% (81-86) | 148/897 = 16.5% (14-19) | 1374/1794 = 76.6% (75-78) |
| kind: removed_unanswerable | - | - | - | 1300/1604 = 81.0% (79-83) | 304/1604 = 19.0% (17-21) | 1300/1604 = 81.0% (79-83) |
| kind: written_unanswerable | - | - | - | 766/1000 = 76.6% (74-79) | 234/1000 = 23.4% (21-26) | 766/1000 = 76.6% (74-79) |
