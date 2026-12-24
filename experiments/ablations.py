"""Further cells of Tables 2 and 3 and of Figure 2, run after the pre-specified test run with the same anchors, cards and
prompts. The cells are:
  Table 2    C0 on recall and use of M; X0 one day after a lesson
  Figure 2   B-prompt-free on frequency and spacing; F2 on forgetting
  Table 3a   X0
  Table 3b   W0 and the null revision card

Usage: python -m experiments.ablations run judge analyze      (after rq2 and rq3)
"""

from experiments import common as C
from experiments import rq2, rq3
from learnsim.runner import load, run_units

OUT = C.RUNS / "ablations"
CELLS = [
    ("P3", "generated-d1", "LS-X0"),
    *(("P0", c, "LS-C0") for c in ("know", "know-unc", "mis")),
    *(("P2", c, "B-prompt-free") for c in ("once", "massed", "spaced")),
    *(("P1", c, "LS-F2") for c in ("d0", "d60")),
]
EFFECTS = {
    "forgetting: recall(d0)-recall(d60)": "LS-F2",
    "frequency: recall(massed)-recall(once)": "B-prompt-free",
    "spacing: recall(spaced)-recall(massed)": "B-prompt-free",
}
rq3.KINDS_A["LS-X0"] = ("LearnSim", {"execution": "X0"})
rq3.KINDS_B.update({"LS-W0": ("LearnSim", {"revision": "W0"}), "LS-Wnull": ("LearnSim", {"revision": "W-null"})})
REVISION = ("LS-W0", "LS-Wnull")


def analyze(split):
    f = lambda x: load(OUT / f"{split}_{x}.jsonl")
    cells = rq2.cells_of(f("rq2"))
    res = {
        "levels": {
            f"{p}|{kind}|{cond}": {k: C.level(L, k) for k in ("recall", "mis", "dk")}
            for (p, kind, cond), L in cells.items()
        },
        "effects": {
            f"{name} | {EFFECTS[name]}": rq2.effect(cells, p, typ, args, EFFECTS[name])
            for name, p, typ, args in rq2.EFFECTS
            if name in EFFECTS
        },
        "a": rq3.summary_a(f("a")),
        "b": rq3.summary_b(f("b"), f("b_judge")),
    }
    for k, v in res["levels"].items():
        print(f"{k:32s} recall {v['recall'][0]:.2f}  misconception {v['mis'][0]:.2f}")
    for k, v in res["effects"].items():
        print(f"{k:56s} {C.fmt(v, signed=True)}")
    rq3.show(res["a"], res["b"])
    C.save(res, OUT / f"{split}_summary.json")


def main():
    a = C.parser(__doc__, "run", "judge", "analyze").parse_args()
    f = lambda x: OUT / f"{a.split}_{x}.jsonl"
    if "run" in a.commands:
        run_units(rq2.make_units(CELLS, a.split, a.limit), rq2.fn, f("rq2"), "ablations-rq2", a.workers)
        run_units(rq3.units_a(a.split, a.limit, ["LS-X0"]), rq3.fn_a, f("a"), "ablations-rq3a", a.workers)
        U = rq3.units_b(a.split, a.limit, REVISION, ["single", "probe"]) + rq3.units_b(
            a.split, a.limit or 60, REVISION, ["tutor"]
        )
        run_units(U, rq3.fn_b, f("b"), "ablations-rq3b", a.workers)
    if "judge" in a.commands:
        run_units(
            [r for r in load(f("b")) if r["proto"] == "tutor"], rq3.judge_b, f("b_judge"), "ablations-judge", a.workers
        )
    if "analyze" in a.commands:
        analyze(a.split)


if __name__ == "__main__":
    main()
