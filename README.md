<h1 align="center">LearnSim</h1>
<p align="center"><b>Learning Like a Student, Not Like an LLM:<br>Student Simulation with Exchangeable Theories of Learning</b></p>
<p align="center"><i>Anonymous code and data for a paper under review</i></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="cards/README.md">Cards</a> ·
  <a href="data/README.md">Data</a> ·
  <a href="prereg/README.md">Pre-specified effects</a>
</p>

<p align="center"><img src="assets/overview.png" width="860" alt="Overview of LearnSim"></p>

LLM-simulated students tend to learn like LLMs: they switch answers after any correction, rarely forget, and show
knowledge they were never taught. In **LearnSim**, theories of learning decide how a student learns. Each theory is
stated in words on a *mechanism card*. The LLM does not play the student; it executes the cards, one call at a time, on
a memory that is kept outside of it. Changing a card changes how the student learns.

## Quick start

Python 3.10 or later and any OpenAI-compatible endpoint:

```bash
pip install -r requirements.txt
cp .env.example .env               # endpoint, API key and model names
python examples/quickstart.py      # about 50 short calls
```

The example simulates one student who believes that a cube root is found by dividing by 3. The student gets feedback on
the cube root of 27 and is then asked for the cube root of 216. Only the revision card differs between the columns:

| Feedback before the question | `W1` misconception-gated | `W2` conceptual change | `W0` neutral |
|:--|:-:|:-:|:-:|
| "That's not the right answer." | 72 | 72 | *I don't know* |
| the faulty idea is pointed out, twice | *I don't know* | 72 | *I don't know* |
| the idea is refuted and a better way explained | 72, *now in doubt* | 6 | 6 |

This is the output of one run with `deepseek-v4.1-flash`; replies vary between runs. The student's own account of cube
roots shows why. With `W2`, after the second and the third kind of feedback, it ends:

> A tutor told me that dividing by 3 is wrong here, that a cube root is not a third of the number. I heard that, but they
> didn't show me a way that makes sense to put in its place, so I still stick with my own way.

> Instead I should look for the number that gives 27 when you multiply three of them together: n x n x n = 27. That makes
> sense to me now, so I don't use my dividing way anymore, though I still remember it.

### Using it in your own code

```python
from learnsim import LearnSimStudent

student = LearnSimStudent(
    memory={"long": [{"id": "k1", "kc": "Calculate cube roots", "account": "...", "history": []}]},
    sid="student-1",                               # students with different ids are sampled independently
    cards={"forgetting": "F2", "revision": "W2"},  # all other cards keep their defaults
    personal={"forgetting": "Things I've learned properly stay with me."},  # optional, its own words
)
student.learn({"type": "feedback", "source": "tutor", "kc": "Calculate cube roots", "content": "..."})
student.end_session()
student.advance(day=7)
student.answer("What is the cube root of 216?\nA) 6\nB) 72", stem="What is the cube root of 216?")

student.accounts()   # what the student now remembers, in its own words
student.mem.audit    # every operation on its memory: which card asked for it, and whether it was allowed
```

## How it works

A student is a **memory state** (what it knows) and a **memory mechanism** (how that changes). The state holds one item
per knowledge component: the student's first-person account of it and a history of learning episodes. The mechanism has
six slots, and each slot takes one card.

| Slot | When it acts | Default card | Alternatives in the paper |
|:--|:--|:--|:--|
| encoding | an event brings something new | `G1` generation effect | `G0` |
| revision | an event concerns something already in memory | `W1` misconception-gated revision | `W2` conceptual change, `W0` |
| consolidation | a session ends | `C1` consolidation at the end of a session | `C0` |
| forgetting | time passes | `F1` time-based decay | `F2` spacing-sensitive decay, `F0` |
| retrieval | the student faces a task | `R1` cue-dependent recall | `R0` |
| execution | the student answers | `X1` memory-bounded execution | `X0` |

Three things keep the theory, rather than the LLM, in charge:

- **One card per call.** The LLM applies a single rule to the event and the items concerned, and returns operations.
- **Memory is outside the LLM.** The framework carries out only the operations the card may use, and logs all of them.
- **Answers come from recalled accounts.** The LLM that writes the answer does not see the rest of the memory, and sees
  the answer options only if the question makes no sense without them.

[`docs/framework.md`](docs/framework.md) maps the notation of the paper to the code, and
[`cards/README.md`](cards/README.md) explains the cards and how to write a new one.

## Repository structure

```
LearnSim
├── learnsim/          the framework: cards, memory, operators, students, baselines, LLM client, judge
├── cards/             mechanism cards, one YAML file per card
├── data/              questions, initial memories, feedback messages
├── experiments/       one module per experiment; tables.py and figures.py build the tables and figures
├── scripts/           construction of the data, and run_all.sh
├── prereg/            the effects fixed before the test run, with hashes of the frozen cards and data
├── docs/              framework, reproduction, blind annotation
├── examples/          quick start
└── tests/             offline tests, no API key needed
```

## Reproducing the paper

```bash
python -m unittest                    # offline, under a second
python prereg/verify.py               # cards, data and effects are those frozen before the test run
bash scripts/run_all.sh smoke         # the whole pipeline on three development anchors
bash scripts/run_all.sh               # the full test run
```

Every command can be interrupted and repeated: finished units are skipped and replies are cached. Results are written to
`runs/`, which is not part of this repository. [`docs/reproduce.md`](docs/reproduce.md) lists the command behind each
table and figure, the replication with a second LLM, and the cost.

## License

The code and the cards are released under the [MIT License](LICENSE). The questions are derived from data by Eedi and keep
the licenses of their sources, which exclude commercial use; see [`data/README.md`](data/README.md).
