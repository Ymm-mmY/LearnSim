"""Tests of all pre-specified differences (Table 6): for the student whose card predicts a difference, the estimate, its
95% interval and the Holm-adjusted bootstrap p-value; for the control card, an equivalence test (90% interval within
+-0.10). No new runs: reads the results of rq2.

Usage: python -m experiments.prespecified test
"""

from experiments import common as C
from experiments import rq2
from learnsim.llm import STUDENT_MODEL
from learnsim.runner import load

MARGIN = 0.10
STUDENTS = {  # effect -> (student whose card predicts it, control)
    "bounded: recall(know)-recall(know-unc)": ("LS", "LS-X0"),
    "forgetting: recall(d0)-recall(d60)": ("LS", "LS-F0"),
    "forgetting: recall(d7)-recall(d60)": ("LS", "LS-F0"),
    "forgetting: recall(d1)-recall(d21)": ("LS", "LS-F0"),
    "frequency: recall(massed)-recall(once)": ("LS", "LS-F2"),
    "spacing: recall(spaced)-recall(massed)": ("LS-F2", "LS"),
    "selective: mis(generic)-mis(targeted+bare)": ("LS", "LS-W0"),
    "selective: mis(misaligned)-mis(targeted+bare)": ("LS", "LS-W0"),
    "gradual: mis(targeted)-mis(targeted+bare)": ("LS", "LS-W2"),
    "refutation: mis(expository)-mis(refutation)": ("LS-W2", "LS"),
}


def distribution(cells, p, typ, args, kind):
    """Estimate and bootstrap distribution of a difference."""
    if typ == "pdiff":
        ka, kb, cond, key = args
        a, b = (C.per_anchor(rq2.cell(cells, p, k, cond), key) for k in (ka, kb))
    else:
        a, b = (C.per_anchor(rq2.cell(cells, p, kind, c), args[2]) for c in args[:2])
    if typ == "udiff":
        return C.mean(a.values()) - C.mean(b.values()), C.bootstrap(a, b)
    d = {q: a[q] - b[q] for q in a if q in b}
    return C.mean(d.values()), C.bootstrap(d)


def quantile(dist, x):
    return round(dist[int(x * len(dist))], 4)


def holm(ps):
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = round(running, 4)
    return adjusted


def test(split):
    cells = rq2.cells_of(r for r in load(rq2.OUT / f"{split}_runs.jsonl") if r["model"] == STUDENT_MODEL)
    res = []
    for name, p, typ, args in rq2.EFFECTS:
        if typ == "level":
            continue
        student, control = STUDENTS.get(name, (None, None))
        est, dist = distribution(cells, p, typ, args, student)
        row = {
            "effect": name,
            "student": student,
            "estimate": round(est, 4),
            "ci95": [quantile(dist, 0.025), quantile(dist, 0.975)],
            "p": min(1.0, 2 * min(sum(x <= 0 for x in dist), sum(x >= 0 for x in dist)) / len(dist)),
        }
        if control:
            est, dist = distribution(cells, p, typ, args, control)
            lo, hi = quantile(dist, 0.05), quantile(dist, 0.95)
            row["control"] = {
                "student": control,
                "estimate": round(est, 4),
                "ci90": [lo, hi],
                "equivalent": lo > -MARGIN and hi < MARGIN,
            }
        res.append(row)
    for row, p in zip(res, holm([r["p"] for r in res])):
        row["p_holm"], row["pass"] = p, row["estimate"] > 0 and p < 0.05
        c = row.get("control")
        print(
            f"{row['effect']:50s} {row['estimate']:+.2f} [{row['ci95'][0]:+.2f}, {row['ci95'][1]:+.2f}]  p={p:.3f} "
            f"{'pass' if row['pass'] else '-':4s}"
            + (f"  {c['student']} {c['estimate']:+.2f} {'= 0' if c['equivalent'] else ''}" if c else "")
        )
    print(sum(r["pass"] for r in res), "of", len(res), "pass")
    C.save(res, C.RUNS / f"prespecified_{split}.json")


if __name__ == "__main__":
    test(C.parser(__doc__, "test").parse_args().split)
