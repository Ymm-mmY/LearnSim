"""The tables of the paper as Markdown, from the summaries of a run. Missing results are shown as "-".

Usage: python -m experiments.tables rq1 state rq3 replication prespecified controls | all
`replication` compares this run with a second one:  LEARNSIM_REPLICATION=glm-5.2 python -m experiments.tables replication
"""

import os

from experiments import common as C
from experiments import rq2
from experiments.prespecified import STUDENTS

BASELINES = [(b, b) for b in C.BASELINES]


def show(title, header, rows):
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(str(x).ljust(w) for x, w in zip(r, widths)) + " |"
    print(f"\n**{title}**\n\n{line(header)}\n|" + "|".join("-" * (w + 2) for w in widths) + "|")
    print("\n".join(map(line, rows)))


def num(v, signed=False, star=False):
    """A proportion, or a difference with its sign; * marks differences whose 95% interval excludes zero."""
    if not v or v[0] is None:
        return "-"
    return f"{v[0]:+.2f}{'*' if star and C.significant(v) else ''}" if signed else f"{v[0]:.2f}"


def get(d, *keys):
    """d[k1][k2]..., or None"""
    for k in keys:
        d = (d or {}).get(k)
    return d


def summary(name, split, run=C.RUNS):
    """The summary of rq2 or rq3 together with the cells that ablations.py added."""
    s, extra = (C.read(run / f"{x}/{split}_summary.json") or {} for x in (name, "ablations"))
    return {part: {**extra.get(part, {}), **s.get(part, {})} for part in ("levels", "effects", "a", "b")}


def rq1(split):
    s = C.read(C.RUNS / f"rq1/{split}_summary.json") or {}
    columns = ("card", "rule", "para", "null", "shuf")
    show(
        "Table 1. Decisions that follow the rule of each card (RQ1)",
        ["Card", "Full card", "Rule only", "Paraphrase", "Null", "Shuffled"],
        [[t, *(num(r[c] if t != "mean" else [r[c]]) for c in columns)] for t, r in s.items()],
    )


def state(split):
    L = summary("rq2", split)["levels"]
    show(
        "Table 2. Performance follows memory (RQ2)",
        ["Student", "Covered", "Not covered", "Applies M", "Next day"],
        [
            [
                label,
                *(
                    num(get(L, f"{p}|{k}|{c}", key))
                    for p, c, key in (
                        ("P0", "know", "recall"),
                        ("P0", "know-unc", "recall"),
                        ("P0", "mis", "mis"),
                        ("P3", "generated-d1", "recall"),
                    )
                ),
            ]
            for k, label in BASELINES + [("LS", "**LearnSim**"), ("LS-X0", "X1 -> X0"), ("LS-C0", "C1 -> C0")]
        ],
    )


def rq3(split):
    s = summary("rq3", split)
    ls = [("LS", "**LearnSim**"), ("LS-W0", "W1 -> W0"), ("LS-Wnull", "W1 -> null"), ("LS-X0", "X1 -> X0")]
    show(
        "Table 3a. Switches to the right answer after feedback (RQ3)",
        ["Student", "Targeted", "Misaligned", "Generic", "SFS"],
        [
            [
                label,
                *(num(get(s["a"], k, t)) for t in ("targeted", "misaligned", "generic")),
                num(get(s["a"], k, "SFS"), signed=True),
            ]
            for k, label in [("Original", "Original prompt"), *BASELINES, *ls]
        ],
    )
    show(
        "Table 3b. Accuracy above chance on a KC that was never learned (RQ3)",
        ["Student", "Single", "Probe", "Tutor", "Uses the method (tutor)"],
        [
            [
                label,
                *(num(get(s["b"], k, p, "above_chance"), signed=True) for p in ("single", "probe", "tutor")),
                num(get(s["b"], k, "tutor", "method")),
            ]
            for k, label in BASELINES + ls
        ],
    )


def replication(split):
    other = C.RUNS.parent / os.environ.get("LEARNSIM_REPLICATION", "glm-5.2")
    rows, runs = [], [(C.RUNS, False), (other, True)]
    values = lambda f: [x for run, with_baseline in runs for x in f(run, with_baseline)]

    def compliance(run, with_baseline):
        s = C.read(run / f"rq1/{split}_summary.json")
        return [num([get(s, "mean", c)]) if s else "-" for c in ("card", "shuf")] + (["-"] if with_baseline else [])

    rows.append(["RQ1 compliance, mean of 8 cards", *values(compliance)])
    controls = {
        **STUDENTS,
        "state: recall(know)": ("LS", "LS-X0"),
        "state: mis(mis)": ("LS", "LS-X0"),
        "consolidation: recall(generated-d1)": ("LS", "LS-C0"),
        "resist generic: mis(generic)": ("LS", "LS-W0"),
    }
    for name, _, typ, _ in rq2.EFFECTS:

        def effect(run, with_baseline):
            E, (student, control) = summary("rq2", split, run)["effects"], controls.get(name, (None, None))
            f = lambda k: num(E.get(f"{name} | {k}" if k else name), typ != "level", star=True)
            return [f(student), f(control) if control else "-"] + (
                [f("B-prompt") if student else "-"] if with_baseline else []
            )

        rows.append([name + (f" ({controls[name][1]})" if name in controls else ""), *values(effect)])
    for label, part, keys, control in (
        ("RQ3a SFS (LS-W0)", "a", ("SFS",), "LS-W0"),
        ("RQ3b above chance, tutor (LS-X0)", "b", ("tutor", "above_chance"), "LS-X0"),
    ):
        rows.append(
            [
                label,
                *values(
                    lambda run, with_baseline: [
                        num(get(summary("rq3", split, run)[part], k, *keys), signed=True, star=True)
                        for k in ("LS", control) + (("B-prompt",) if with_baseline else ())
                    ]
                ),
            ]
        )
    show(
        "Table 7. All pre-specified effects with two student LLMs (control in brackets; *: 95% interval excludes zero)",
        ["Measure (control)", C.RUNS.name, "control", other.name, "control", "B-prompt"],
        rows,
    )


def prespecified(split):
    rows = C.read(C.RUNS / f"prespecified_{split}.json") or []
    show(
        "Table 8. Pre-specified differences",
        ["Effect", "Student", "Estimate", "p (Holm)", "Pass", "Control", "Equivalent to zero"],
        [
            [
                r["effect"],
                r["student"] or "personal",
                f"{r['estimate']:+.2f}",
                f"{r['p_holm']:.3f}",
                "yes" if r["pass"] else "no",
                f"{r['control']['estimate']:+.2f}" if "control" in r else "-",
                {True: "yes", False: "no"}[r["control"]["equivalent"]] if "control" in r else "-",
            ]
            for r in rows
        ],
    )


def controls(split):
    s = C.read(C.RUNS / f"controls/{split}_summary.json") or {"effects": {}}
    students = ("LS", "LS-nomem", "B-cardprompt", "B-cardprompt-free", "B-mem", "B-mem-free")
    show(
        "Table 9. The six effects without external memory and with hidden options (*: 95% interval excludes zero)",
        ["Effect", "LearnSim", "no memory", "B-cardprompt", "options hidden", "B-mem", "options hidden"],
        [[e, *(num(r.get(k), signed=True, star=True) for k in students)] for e, r in s["effects"].items()],
    )


def main():
    tables = {f.__name__: f for f in (rq1, state, rq3, replication, prespecified, controls)}
    a = C.parser(__doc__, *tables, "all").parse_args()
    for name, table in tables.items():
        if name in a.commands or "all" in a.commands:
            table(a.split)


if __name__ == "__main__":
    main()
