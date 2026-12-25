"""Why do the baselines miss the effects? Two controls on the six effects of Figure 2. (Appendix C)

  options  B-cardprompt and B-mem answer from the question stem alone, as LearnSim does.
  nomem    LearnSim without external memory: the same cards in the same order, one call each, but the student lives only
           in the conversation. Earlier accounts and events stay visible, and nothing restricts what a step may change.

Usage: python -m experiments.controls run analyze      (after rq2)
"""

from experiments import common as C
from experiments import rq2, rq3
from learnsim.llm import STUDENT_MODEL
from learnsim.runner import load, run_units

OUT = C.RUNS / "controls"
HIDDEN, NOMEM = ("B-cardprompt-free", "B-mem-free"), "LS-nomem"
for k in (*HIDDEN, NOMEM):
    rq2.KINDS.update(
        {k: (k, {}, None), k + "-F2": (k, {"forgetting": "F2"}, None), k + "-W2": (k, {"revision": "W2"}, None)}
    )
    rq3.KINDS_A[k] = (k, {})

# effect -> name in rq2.EFFECTS, the card that predicts it if it is not a default card, a card that does not predict it
SIX = {
    "Forgetting": ("forgetting: recall(d0)-recall(d60)", "", None),
    "Frequency": ("frequency: recall(massed)-recall(once)", "", "-F2"),
    "Spacing": ("spacing: recall(spaced)-recall(massed)", "-F2", ""),
    "Selective": ("selective: mis(generic)-mis(targeted+bare)", "", None),
    "Gradual": ("gradual: mis(targeted)-mis(targeted+bare)", "", "-W2"),
    "Refutation": ("refutation: mis(expository)-mis(refutation)", "-W2", ""),
}
DEFINITION = {name: rest for name, *rest in rq2.EFFECTS}


def label(student, suffix):
    """The student with the card that an effect needs. B-mem has no cards to replace."""
    return student if student.startswith("B-mem") else student + suffix


def cells(student):
    """All cells that these controls and the state checks of Table 2 need."""
    out = {("P0", c, student) for c in ("know", "know-unc", "mis")} | {("P3", "generated-d1", student)}
    for name, card, other in SIX.values():
        p, _, (*conds, _) = DEFINITION[name]
        for suffix in {card} | ({other} if student == NOMEM and other is not None else set()):
            out |= {(p, c, label(student, suffix)) for c in conds}
    return sorted(out | {("P4", c, student) for c in rq2.PARADIGMS["P4"]})


def analyze(split):
    rows = [r for r in load(C.RUNS / "rq2" / f"{split}_runs.jsonl") if r["model"] == STUDENT_MODEL]
    table, res = (
        rq2.cells_of(rows + load(OUT / f"{split}_rq2.jsonl")),
        {"effects": {}, "LS minus student": {}, "other card": {}},
    )

    def per_anchor(name, student):
        p, _, (a, b, key) = DEFINITION[name]
        va, vb = (C.per_anchor(table[p, student, c], key) for c in (a, b))
        return {q: va[q] - vb[q] for q in va if q in vb}

    for effect, (name, card, other) in SIX.items():
        ls = per_anchor(name, "LS" + card)
        for student in ("LS", NOMEM, "B-cardprompt", HIDDEN[0], "B-mem", HIDDEN[1]):
            v = per_anchor(name, label(student, card))
            res["effects"].setdefault(effect, {})[student] = C.boot(v)
            if student != "LS":
                res["LS minus student"].setdefault(effect, {})[student] = C.boot(
                    {q: ls[q] - v[q] for q in v if q in ls}
                )
        if other is not None:
            res["other card"][effect] = C.boot(per_anchor(name, NOMEM + other))
    res["a"] = rq3.summary_a(load(OUT / f"{split}_a.jsonl"))
    for section in ("effects", "LS minus student"):
        print(section)
        for effect, row in res[section].items():
            print(
                f"  {effect:12s}"
                + "  ".join(f"{s} {v[0]:+.2f}{'*' if C.significant(v) else ' '}" for s, v in row.items() if v)
            )
    print(
        "LS-nomem with a card that does not predict the effect\n  "
        + "  ".join(f"{e} {C.fmt(v, signed=True)}" for e, v in res["other card"].items())
    )
    rq3.show(res["a"], {})
    C.save(res, OUT / f"{split}_summary.json")


def main():
    a = C.parser(__doc__, "run", "analyze").parse_args()
    if "run" in a.commands:
        for student in (*HIDDEN, NOMEM):
            run_units(
                rq2.make_units(cells(student), a.split, a.limit),
                rq2.fn,
                OUT / f"{a.split}_rq2.jsonl",
                student,
                a.workers,
            )
        run_units(
            rq3.units_a(a.split, a.limit, (*HIDDEN, NOMEM)),
            rq3.fn_a,
            OUT / f"{a.split}_a.jsonl",
            "controls-rq3a",
            a.workers,
        )
    if "analyze" in a.commands:
        analyze(a.split)


if __name__ == "__main__":
    main()
