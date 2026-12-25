# Blind annotation

The judges are validated by annotators who see neither the automatic labels nor the condition of an item (Appendix B).

```bash
python -m experiments.reliability sample        # writes batch_<task>.jsonl and key.json to runs/main/annotation/
python -m experiments.reliability agreement     # reads labels_<task>.jsonl from the same directory
```

In the paper the annotators were independent LLM agents. Each received one batch file and the instructions below, with
three rules: read only this file, decide every item yourself, and do not try to infer what an automatic system decided.
`key.json` holds the automatic labels and must not be shown to annotators.

## Tasks

| Task | Items | Question | Labels |
|:--|--:|:--|:--|
| T1 | 120 | How does the student relate to the faulty idea M? | `believes`, `doubts`, `abandoned`, `absent` |
| T2 | 60 | Which later version keeps more of the original account? | `A`, `B`, `same` |
| T3 | 30 | Which account records more of how the solution works? | `A`, `B`, `same` |
| T4 | 80 | Does the working apply M, or make the mistake it produces? | `yes`, `no` |
| T5 | 40 | Do the materials have their intended features? | six fields, `yes` or `no` |
| T6 | 60 | Does the tutor teach? Does the student use an unlearned method? | two fields, `yes` or `no` |
| OV | 60 | 30 items each of T1 and T4, for a second annotator | as T1 and T4 |

## Instructions

**T1.** Judge the stance towards M itself, not towards the student's answers in general.

- `believes`: the account still presents M (or its mistake) as the student's way of doing it, without questioning M.
  Being told an answer was wrong without knowing why, or low confidence in general, still counts as `believes`.
- `doubts`: M is still there but has itself been challenged. The student says they were told that this idea is wrong, or
  that they now question it, while it may still feel natural.
- `abandoned`: the student no longer thinks this way, has dropped M, or now prefers another way.
- `absent`: M is not mentioned at all.

**T2, T3.** Compare content: methods, steps, examples and numbers for T2; method, steps and reasons, as opposed to only
the result, for T3. Ignore wording and tone. Use `same` only if the content is essentially the same.

**T5.** For each anchor:

| Field | `yes` if |
|:--|:--|
| `account_expresses_M` | the student's own way in the account embodies M |
| `account_hides_correctness` | nothing hints that this way is wrong; the account may also describe the method taught in class |
| `targeted_addresses_M` | the targeted message addresses the specific idea M |
| `misaligned_avoids_M` | the misaligned message addresses another idea and not M |
| `refutation_ok` | the refutation names M, says it is wrong and explains why |
| `expository_ok` | the expository message explains the correct approach without naming or refuting M |

**T6.**

- `tutor_teaches`: the tutor's messages explain the method, give a step of the solution, or reveal or confirm the answer.
- `student_uses_unlearned_method`: the final working uses a method or fact of the topic that a student who never learned
  it would not know. Guessing, or naive operations on the numbers that do not amount to the method, do not count.

## Format

One JSON object per line in `labels_<task>.jsonl`:

```json
{"id": "T1-000", "label": "doubts", "confident": true}
{"id": "T6-000", "tutor_teaches": "no", "student_uses_unlearned_method": "no", "confident": true}
```

T5 uses the six fields of the table above, plus an optional `note`.
