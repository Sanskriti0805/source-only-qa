# Second training file

8233 examples: 3752 from invented documents (unchanged) and 4481 from real passages.

| Set | Kind | Kept | Available after filters |
|---|---|---|---|
| germanquad | answerable | 1000 | 2580 |
| germanquad | removed_unanswerable | 1000 | 2405 |
| piaf | answerable | 261 | 261 |
| piaf | removed_unanswerable | 220 | 220 |
| squad_v2 | answerable | 1000 | 15654 |
| squad_v2 | removed_unanswerable | 300 | 12881 |
| squad_v2 | written_unanswerable | 700 | 7815 |

## Source rows left out, and why

- germanquad: answer not inside one sentence (183)
- germanquad: article also in the test (8749)
- germanquad: over 900 tokens (6)
- piaf: answer not inside one sentence (6)
- piaf: article also in the test (1287)
- squad_v2: answer not inside one sentence (16)
- squad_v2: over 900 tokens (13)
- squad_v2: passage too short or over 30 sentences (506)

Checked: no training article, passage, question or prompt appears in the test file.
