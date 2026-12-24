# Data

| File | Content |
|:--|:--|
| `questions/items.json` | multiple-choice mathematics questions whose distractors are labelled with misconceptions |
| `questions/needs_options.json` | whether a question can only be answered with its options (blind check) |
| `memories/anchors.json` | the anchor questions and the questions that belong to each |
| `memories/accounts.jsonl` | methods (`kind: method`) and faulty ways (`kind: bug`) in a student's words, with their blind checks |
| `memories/initial_memories.jsonl` | the three initial memories of the 179 anchors whose texts passed all checks (36 development, 143 test) |
| `memories/question_checks.json` | which test questions the remembered method or faulty way leads through (blind check) |
| `memories/development_anchors.json` | anchors that were used while designing the framework |
| `feedback/feedback.json` | the tutor's messages for every anchor, with their blind checks |
| `feedback/feedback_claude.json` | the same types of messages by another model family, for 65 test anchors |

An **anchor** is a question together with everything its student needs:

| Field in `anchors.json` | Meaning |
|:--|:--|
| `qid`, `construct`, `subtopic`, `topic` | the anchor question; its construct is the knowledge component (KC) |
| `held`, `contrast` | the misconception M that the student may hold, and another one for misaligned feedback |
| `example_q`, `mis_example` | the questions remembered as examples of the method and of M |
| `iso_know`, `iso_mis` | the test questions for the KC and for M; never part of a memory |
| `near`, `far`, `far2`, `*_ex` | other KCs the student has learned, and their examples |
| `split` | `dev` or `test`; no construct appears in both |
| `held_out` | the questions that must not appear in any memory |
| `construct_id`, `v1_split` | identifiers used only while building the data |

The initial memories are `S-know` (has learned the KC), `S-mis` (was taught the KC but follows M) and `S-none` (has never
learned the KC). The files are byte-identical to those frozen before the test run (`python prereg/verify.py`).

## Sources and licenses

| Source | Used for | License |
|:--|:--|:--|
| [Eedi: Mining Misconceptions in Mathematics](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics) (2024) | questions, answers, misconception labels | CC BY-NC 4.0 |
| [Eedi Misconceptions Graph v1.0](https://huggingface.co/datasets/Eedi/Eedi-Misconceptions-Graph) | constructs, topics, prevalence of misconceptions | CC BY 4.0 |

We kept text-only questions with labelled distractors, joined both sources, and added the accounts, the feedback and the
checks, which were written by language models. The files in this directory may be used under CC BY-NC 4.0 with
attribution to Eedi. They describe simulated students and contain no records of real students.

The text of the questions is unchanged, including errors of the original character recognition. In one question, for
example, a star appears as the character U+5E74.

## Rebuilding

The experiments need none of this. To rebuild the files, put the sources into `data/raw/`:

```
data/raw/eedi_ir/queries_w_rels.parquet
data/raw/eedi_graph/construct-map.csv
data/raw/eedi_graph/misconception-map.csv
```

The first file is the competition data in the format of this
[mirror](https://huggingface.co/datasets/cdtmc/eedi-ir); the other two belong to the Misconceptions Graph.

```bash
python -m scripts.build_items                 # questions/items.json
python -m scripts.build_memories select       # memories/anchors.json
python -m scripts.build_memories write        # memories/accounts.jsonl           (judge model)
python -m scripts.build_memories assemble     # memories/initial_memories.jsonl
python -m scripts.write_feedback              # feedback/feedback.json            (judge model)
python -m scripts.check_questions options     # questions/needs_options.json      (judge model)
python -m scripts.check_questions coverage    # memories/question_checks.json     (judge model)
```

The steps without a model are deterministic and reproduce the files exactly. The others call the judge model, so their
texts will differ.
