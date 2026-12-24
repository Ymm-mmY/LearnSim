# Mechanism cards

A card states one theory of learning in words, for one of the six slots of a student's memory mechanism.

## Cards in this repository

| Slot | Theory cards | Neutral | Null |
|:--|:--|:--|:--|
| encoding | `G1` generation effect | `G0` everything is stored alike | `G-null` |
| revision | `W1` misconception-gated revision, `W2` conceptual change | `W0` any correction is accepted | `W-null` |
| consolidation | `C1` consolidation at the end of a session | `C0` nothing outlasts the session | `C-null` |
| forgetting | `F1` time-based decay, `F2` spacing-sensitive decay | `F0` nothing fades | `F-null` |
| retrieval | `R1` cue-dependent recall | `R0` everything is recalled | `R-null` |
| execution | `X1` memory-bounded execution with repair | `X0` free answering | `X-null` |

- A **neutral** card describes a student without the mechanism, for example one who never forgets. It serves as the lesion in RQ2.
- A **null** card states no rule at all and shows what the LLM does on its own.
- `<id>-p` is a **paraphrase** of a theory card: the same rule in other words, used in RQ1.
- `X1-dialog` is `X1` for replies in a conversation. A student with `X1` uses it automatically in `reply()`.

`_shared/preamble.yaml` holds the instructions that accompany every card. They explain the task and contain no theory.

## Fields

| Field | Read by the LLM | Content |
|:--|:-:|:--|
| `rule` | yes | what the theory prescribes, in the third person, the same for every student |
| `first_person` | yes | how this plays out, in the student's own words; can be replaced for one student (`personal=...`) |
| `ops` | yes, enforced | the memory operations the card may use |
| `id`, `slot`, `type`, `version`, `title` | no | identification |
| `theory` | no | the claim behind the rule, its sources, and what is our own operationalisation |
| `signatures` | no | behaviour that the theory predicts, tested in the experiments |
| `shuffle_partner` | no | the card that takes its place in the shuffled condition of RQ1 |

## Writing a new card

1. Copy a card of the same slot, give it a new `id`, and save it as `cards/<slot>/<id>.yaml`.
2. Write the `rule`: when the card applies, what happens then, and what happens in all other cases. State the cases in
   words that the LLM can check against an event or an account; avoid parameters.
3. Write the `first_person` text without contradicting the rule.
4. Keep `ops` as small as the rule allows.
5. Use it: `LearnSimStudent(memory, sid, cards={"<slot>": "<id>"})`.

Before trusting a card, test whether the LLM follows it because of its content: compare it with its null card and with a
card that states another rule, as `experiments/rq1.py` does.
