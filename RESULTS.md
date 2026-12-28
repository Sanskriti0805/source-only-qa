# Results, 29 Dec 2026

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
