# Effects fixed before the test run

Cards, prompts, code, data and the list of predicted effects were frozen on 2026-12-19, before any test anchor was run.
[`plan.json`](plan.json) holds the list with its outcome definitions, and SHA-256 hashes of the frozen data files and of
the text of every card. Check them with:

```bash
python prereg/verify.py
```

The effects are defined once, in `EFFECTS` in [`experiments/rq2.py`](../experiments/rq2.py), and tested by
`python -m experiments.prespecified test`: 13 differences, with Holm-adjusted bootstrap p-values for the student whose
card predicts them and an equivalence test for the control, and 4 levels. Two effects of generation were marked as
exploratory before the test run.

## What changed after the freeze

| Change | Reason |
|:--|:--|
| the student LLM, the results directory and the sampling seed can be selected | replication with `glm-5.2`, second run |
| new control cells: `ablations.py`, `controls.py` | cells that the test run had not covered; not pre-specified |
| new analyses: `long_sequences.py`, `other_feedback.py`, `further.py` | appendix; not pre-specified |
| judge replies that were cut off by the token limit are requested again | see below |
| the code was reorganised for this release | readability |

**Cut-off judge replies.** The judge model always reasons, and its reasoning counts towards the token limit. A small share
of its replies ended before the verdict. `learnsim/llm.py` now detects this from the finish reason and repeats the call
with a higher limit, and a judgement that is still missing is left out instead of being counted. The outcomes of RQ2 and
the switches in RQ3a are read from the chosen option and involve no judge.

**Release.** The released code sends the same prompts as the frozen code. We checked this by replaying a stratified sample
of simulated students of every experiment with both versions and comparing each prompt and outcome. Only random choices
that do not reach a student differ: the option scored for an answer that matches none, and the order in which two
accounts are shown to the judge. In the release, the card `W2` has the name it has in the paper; it was called `W3`
during development. The text of the cards did not change.
