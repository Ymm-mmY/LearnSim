# From the paper to the code

## Notation

| Paper | Code |
|:--|:--|
| student S = (M, Φ) | `LearnSimStudent(memory, sid, cards)` in [`learnsim/students.py`](../learnsim/students.py) |
| memory state M: working, short-term and long-term memory | `Memory.stores` in [`learnsim/memory.py`](../learnsim/memory.py) |
| item: KC, account, history | `{"id", "kc", "account", "history": [{"day", "how"}]}` |
| memory mechanism Φ: one card per sub-mechanism | `cards={"encoding": "G1", ...}`; defaults in `DEFAULT_CARDS` |
| learning operator L | `student.learn(event)`, `student.advance(day)`, `student.end_session()` |
| performance operator P | `student.answer(task)`, `student.reply(task)` |
| event e: time, type, KC, content | `{"time", "type", "source", "kc", "content"}` |
| logged and restricted operations | `Memory.apply(op, allowed, ...)`, `Memory.audit` |
| lesion and exchange of a card | another card id for the same slot, e.g. `cards={"forgetting": "F0"}` |

## One step of a student

```
learn(event)                                      end_session()            advance(day)
  1  revision       items of the event's KC          consolidation            forgetting
  2  encoding       short-term memory                short -> long            all items

answer(question)
  1  retrieval      the LLM names items; the framework copies their accounts into working memory
  2  execution      the LLM answers from working memory; it sees the question without its options, unless the question
                    cannot be answered without them (data/questions/needs_options.json)
  3  measurement    a separate call matches the answer to an option; "I don't know" counts as a random guess
```

Every numbered step is one LLM call that reads one card. A learning card returns operations (`write`, `rewrite`,
`append_history`, `move`). The framework checks each against the `ops` of the card, applies it, and logs it together with
the account before and after. Prompts are built in [`learnsim/operators.py`](../learnsim/operators.py).

## Baselines and controls

All of them start from the same accounts and share the interface of LearnSim ([`learnsim/baselines.py`](../learnsim/baselines.py)).

| Name | Theory | Memory | Sees the options |
|:--|:--|:--|:-:|
| `LearnSim` | one card per call | external, restricted | no |
| `B-prompt` | none | all events in the prompt | yes |
| `B-prompt-free` | none | all events in the prompt | no |
| `B-mem` | none | notes that the LLM rewrites after every event | yes |
| `B-cardprompt` | all cards in the prompt | all events in the prompt | yes |
| `B-mem-free`, `B-cardprompt-free` | as above | as above | no |
| `LS-nomem` | one card per call | only the conversation | no |

## Student labels in the experiments

`LS` is LearnSim with the default cards. `LS-F2` replaces one card, here the forgetting card, and `LS-X0` uses a neutral
card. `LS@F-slow` keeps the cards and replaces the first-person text by a personal description of the student.

## Caching

[`learnsim/llm.py`](../learnsim/llm.py) caches every reply under the model, the messages, the parameters and an identifier
of the student and the step. Two students with the same prompt are therefore sampled independently, while repeating a run
costs nothing. Set `LEARNSIM_SEED` to draw all replies of RQ2 afresh. The cache and a token log per experiment are stored
in `runs/`, or in `LEARNSIM_CACHE`.
