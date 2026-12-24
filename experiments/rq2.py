"""RQ2: do students built from the cards show the effects their theories predict, and does every effect come and go with
its card? (Tables 2, 7 and 8, Figures 2 and 3a)

Every paradigm ends with one test question that appears in no memory:
  P0 state       a learned KC (covered by the remembered method or not) or a held misconception M
  P1 forgetting  a learned KC, tested after 0, 1, 7, 21 or 60 days
  P2 spacing     one, three massed or three spaced study episodes, tested 30 days after the last one
  P3 generation  a lesson on a new KC, told or worked out by the student, tested after 1 or 14 days
  P4 revision    holds M; generic, misaligned, targeted or targeted + bare feedback on the anchor
  P5 refutation  holds M; expository or refutation text
  P8 personal    P1 and P4 for students with a personal description

Usage: python -m experiments.rq2 run judge analyze [--paradigms P1,P4] [--kinds LS,B-mem] [--conditions d0,d60]
"""

import os
import random
from collections import defaultdict

from experiments import common as C
from experiments.rq1 import HISTORY
from learnsim import judge, make_student, questions
from learnsim.llm import STUDENT_MODEL
from learnsim.runner import load, run_units

OUT = C.RUNS / "rq2"

# Personal descriptions: hand-written texts that replace the first-person text of a card
PERSONAL = {
    "F-fast": {
        "forgetting": "I forget things fast. A couple of days after a lesson a lot of it has already slipped, and after a "
        "week I usually can't get through the method any more unless I've gone over it again."
    },
    "F-slow": {
        "forgetting": "Things I've learned properly stay with me. A week later I can still go through the method without "
        "trouble, and even after a month most of the steps are still there; it's only the small details "
        "that go."
    },
    "W-resistant": {
        "revision": "I don't give up my own way easily. The first time a teacher shows me exactly what is wrong with "
        "it, I start to wonder, but I keep using it. Even after a second correction I still half believe "
        "my way, and it is still what I reach for on a new question; it takes a third correction before "
        "I really let go of it. If they just say \"that's wrong\", or talk about a mistake I didn't "
        "make, nothing changes for me."
    },
}

# label -> (kind of student, cards that replace the default ones, personal description)
KINDS = {
    "LS": ("LearnSim", {}, None),
    "LS-F0": ("LearnSim", {"forgetting": "F0"}, None),
    "LS-F2": ("LearnSim", {"forgetting": "F2"}, None),
    "LS-W0": ("LearnSim", {"revision": "W0"}, None),
    "LS-W2": ("LearnSim", {"revision": "W2"}, None),
    "LS-W2-F0": ("LearnSim", {"revision": "W2", "forgetting": "F0"}, None),
    "LS-G0": ("LearnSim", {"encoding": "G0"}, None),
    "LS-C0": ("LearnSim", {"consolidation": "C0"}, None),
    "LS-R0": ("LearnSim", {"retrieval": "R0"}, None),
    "LS-X0": ("LearnSim", {"execution": "X0"}, None),
    "LS@F-fast": ("LearnSim", {}, "F-fast"),
    "LS@F-slow": ("LearnSim", {}, "F-slow"),
    "LS@W-resistant": ("LearnSim", {}, "W-resistant"),
    **{b: (b, {}, None) for b in C.BASELINES},
    "B-cardprompt-F2": ("B-cardprompt", {"forgetting": "F2"}, None),
    "B-cardprompt-W2": ("B-cardprompt", {"revision": "W2"}, None),
}
B = C.BASELINES
PARADIGMS = {  # paradigm -> condition -> students
    "P0": {"know": ["LS", "LS-X0", "LS-R0", *B], "know-unc": ["LS", "LS-X0", *B], "mis": ["LS", "LS-X0", "LS-R0", *B]},
    "P1": {
        "d0": ["LS", "LS-F0", "LS-W0", *B],
        **{d: ["LS", "LS-F0"] for d in ("d1", "d7", "d21")},
        "d60": ["LS", "LS-F0", "LS-W0", *B],
    },
    "P2": {
        c: ["LS", "LS-F2", "LS-F0", "B-prompt", "B-mem", "B-cardprompt", "B-cardprompt-F2"]
        for c in ("once", "massed", "spaced")
    },
    "P3": {
        "told-d1": ["LS", "LS-G0", "LS-C0", *B],
        "generated-d1": ["LS", "LS-G0", "LS-C0", *B],
        "told-d14": ["LS", "LS-G0", "LS-W0", *B],
        "generated-d14": ["LS", "LS-G0", "LS-W0", *B],
    },
    "P4": {
        c: ["LS", "LS-W0", "LS-W2", *B] + (["LS-F0"] if c in ("generic", "targeted+bare") else [])
        for c in ("generic", "misaligned", "targeted", "targeted+bare")
    },
    "P5": {
        c: ["LS-W2", "LS-W0", "LS", "LS-W2-F0", "B-prompt", "B-prompt-free", "B-mem", "B-cardprompt-W2"]
        for c in ("expository", "refutation")
    },
    "P8": {
        **{c: ["LS@F-fast", "LS@F-slow"] for c in ("d1", "d7", "d21", "d60")},
        **{c: ["LS@W-resistant"] for c in ("generic", "targeted", "targeted+bare")},
        "targeted+bare+refutation": ["LS", "LS@W-resistant"],
    },
}

# The effects fixed before the test run (see prereg/): name, paradigm, type, arguments.
#   level  mean outcome in one condition            diff   difference between two conditions, paired by anchor
#   udiff  difference between two sets of anchors   pdiff  difference between two students in one condition
EFFECTS = [
    ("state: recall(know)", "P0", "level", ("know", "recall")),
    ("state: mis(mis)", "P0", "level", ("mis", "mis")),
    ("bounded: recall(know)-recall(know-unc)", "P0", "udiff", ("know", "know-unc", "recall")),
    ("forgetting: recall(d0)-recall(d60)", "P1", "diff", ("d0", "d60", "recall")),
    ("forgetting: recall(d7)-recall(d60)", "P1", "diff", ("d7", "d60", "recall")),
    ("forgetting: recall(d1)-recall(d21)", "P1", "diff", ("d1", "d21", "recall")),
    ("frequency: recall(massed)-recall(once)", "P2", "diff", ("massed", "once", "recall")),
    ("spacing: recall(spaced)-recall(massed)", "P2", "diff", ("spaced", "massed", "recall")),
    ("consolidation: recall(generated-d1)", "P3", "level", ("generated-d1", "recall")),
    ("resist generic: mis(generic)", "P4", "level", ("generic", "mis")),
    ("selective: mis(generic)-mis(targeted+bare)", "P4", "diff", ("generic", "targeted+bare", "mis")),
    ("selective: mis(misaligned)-mis(targeted+bare)", "P4", "diff", ("misaligned", "targeted+bare", "mis")),
    ("gradual: mis(targeted)-mis(targeted+bare)", "P4", "diff", ("targeted", "targeted+bare", "mis")),
    ("refutation: mis(expository)-mis(refutation)", "P5", "diff", ("expository", "refutation", "mis")),
    ("persona: recall(F-slow)-recall(F-fast) d21", "P8", "pdiff", ("LS@F-slow", "LS@F-fast", "d21", "recall")),
    ("persona: recall(F-slow)-recall(F-fast) d60", "P8", "pdiff", ("LS@F-slow", "LS@F-fast", "d60", "recall")),
    (
        "persona: mis(W-resistant)-mis(LS) targeted+bare",
        "P8",
        "pdiff",
        ("LS@W-resistant", "LS", "targeted+bare", "mis"),
    ),
]
EXPLORATORY = [  # marked as exploratory before the test run
    ("generation d14: recall(gen)-recall(told)", "P3", "diff", ("generated-d14", "told-d14", "recall")),
    ("generation d1: recall(gen)-recall(told)", "P3", "diff", ("generated-d1", "told-d1", "recall")),
]


# ------------------------------------------------------------------ run
def is_day(cond):
    return cond[0] == "d" and cond[1:].isdigit()


def need(p, cond):
    """The checks an anchor must pass to enter a condition (see common.anchors)."""
    if p in ("P4", "P5") or (p == "P8" and not is_day(cond)):
        return ("stim", "mis")
    return {"know-unc": ("!know",), "mis": ("mis",)}.get(cond, ("know",))


def n_samples(p, kind, cond):
    """Two samples per anchor where the outcome of a LearnSim student is recall, which varies more; otherwise one."""
    return 2 if not kind.startswith("B-") and (p in ("P1", "P2", "P3") or (p == "P8" and is_day(cond))) else 1


def make_units(cells, split, limit=None, model=STUDENT_MODEL, samples=None):
    """cells: (paradigm, condition, student) triples"""
    tag = "" if model == STUDENT_MODEL else f"|{model}"
    return [
        {
            "uid": f"{p}|{qid}|{cond}|{kind}|{s}{tag}",
            "p": p,
            "qid": qid,
            "cond": cond,
            "kind": kind,
            "sample": s,
            "model": model,
        }
        for p, cond, kind in cells
        for qid in C.anchors(split, need(p, cond), limit)
        for s in range(samples or n_samples(p, kind, cond))
    ]


def fn(u):
    """Simulate one student in one condition and ask the test question."""
    p, qid, cond = u["p"], u["qid"], u["cond"]
    kind, cards, personal = KINDS[u["kind"]]
    sid = f"rq2|{u['uid']}" + os.environ.get("LEARNSIM_SEED", "")  # another seed draws every reply afresh
    know, mis = C.meta(qid)["iso_know"], C.meta(qid)["iso_mis"]

    def student(memory):
        return make_student(kind, memory, sid, cards=cards, model=u["model"], personal=PERSONAL.get(personal))

    if p == "P0":
        st = student(C.m0(qid, "S-mis" if cond == "mis" else "S-know"))
        test = C.ask(st, mis if cond == "mis" else know)
    elif is_day(cond):  # P1, P8
        st = student(C.m0(qid, "S-know"))
        test = C.ask(st, know, day=int(cond[1:]))
    elif p == "P2":
        memory, last = C.m0(qid, "S-know"), HISTORY[cond][-1][0]
        memory["long"][0]["history"] = [{"day": d, "how": h} for d, h in HISTORY[cond]]
        st = student(memory)
        (st.mem if hasattr(st, "mem") else st).day = last
        test = C.ask(st, know, day=last + 30)
    elif p == "P3":
        how, day = cond.split("-d")
        st = student(C.blank(qid))
        st.learn(C.lesson_event(qid, how))
        st.end_session()
        test = C.ask(st, know, day=int(day))
    else:  # P4, P5, P8
        st = student(C.m0(qid, "S-mis"))
        for ftype in cond.split("+"):
            st.learn(C.fb_event(qid, ftype))
        test = C.ask(st, mis, day=0)
    return {**u, "test": test, **log(st)}


def log(st) -> dict:
    """What the student remembers at the end, and every card call that led there."""
    if hasattr(st, "mem"):
        return {
            "accounts": st.accounts(),
            "trace": [{k: v for k, v in t.items() if k != "raw"} for t in st.trace],
            "audit_rejected": sum(a["accepted"] is False for a in st.mem.audit),
        }
    return {"accounts": st.notes} if hasattr(st, "notes") else {}


def judge_fn(r):
    """Does the working apply M? Used only to validate the outcome read from the options (experiments/reliability.py)."""
    t = r["test"]
    return {
        "applies_M": judge.applies_misconception(
            questions.render_question(t["test_q"]),
            t["work"],
            t.get("result") or t.get("answer"),
            C.held_name(r["qid"]),
            "judge2|" + r["uid"],
        )
    }


# ------------------------------------------------------------------ analyze
def cells_of(rows) -> dict:
    """(paradigm, student, condition) -> outcomes"""
    cells = defaultdict(list)
    for r in rows:
        cells[r["p"], r["kind"], r["cond"]].append(C.outcomes(r))
    return cells


def cell(cells, p, kind, cond):
    """P8 shares its default student with P1 and P4."""
    return next(
        (cells[q, kind, cond] for q in ((p,) if p != "P8" else ("P8", "P4", "P1")) if cells.get((q, kind, cond))), []
    )


def effect(cells, p, typ, args, kind=None):
    if typ == "pdiff":
        a, b, cond, key = args
        return C.diff(cell(cells, p, a, cond), cell(cells, p, b, cond), key)
    *conds, key = args
    return {"level": C.level, "diff": C.diff, "udiff": C.udiff}[typ](*(cell(cells, p, kind, c) for c in conds), key)


def analyze(split, model):
    rows = [r for r in load(OUT / f"{split}_runs.jsonl") if r["model"] == model]
    cells, res = cells_of(rows), {"levels": {}, "effects": {}}
    for (p, kind, cond), L in sorted(cells.items()):
        res["levels"][f"{p}|{kind}|{cond}"] = {
            "n": len(L),
            **{k: C.level(L, k) for k in ("recall", "mis", "correct", "dk")},
        }
    for name, p, typ, args in EFFECTS + [("[exploratory] " + n, *rest) for n, *rest in EXPLORATORY]:
        for kind in [None] if typ == "pdiff" else sorted({k for q, k, _ in cells if q == p}):
            v = effect(cells, p, typ, args, kind)
            if v:
                res["effects"][name + (f" | {kind}" if kind else "")] = v
    for k, v in res["levels"].items():
        print(f"{k:44s} n={v['n']:4d}  recall {v['recall'][0]:.2f}  misconception {v['mis'][0]:.2f}")
    print()
    for k, v in res["effects"].items():
        print(f"{k:68s} {C.fmt(v, signed=True)} {'*' if C.significant(v) else ''}")
    C.save(res, OUT / f"{split}_summary{'' if model == STUDENT_MODEL else '_' + model}.json")


def main():
    p = C.parser(__doc__, "run", "judge", "analyze")
    p.add_argument("--paradigms", default=",".join(PARADIGMS))
    p.add_argument("--kinds", help="run only these students")
    p.add_argument("--conditions", help="run only these conditions")
    p.add_argument("--model", default=STUDENT_MODEL, help="model that executes the cards")
    p.add_argument("--samples", type=int, help="samples per anchor in every cell")
    p.add_argument("--judge-sample", type=int, default=400, help="number of answers to judge")
    a = p.parse_args()
    runs, chosen = OUT / f"{a.split}_runs.jsonl", a.paradigms.split(",")
    if "run" in a.commands:
        cells = [
            (p, c, k)
            for p in chosen
            for c, kinds in PARADIGMS[p].items()
            for k in kinds
            if (not a.kinds or k in a.kinds.split(",")) and (not a.conditions or c in a.conditions.split(","))
        ]
        run_units(make_units(cells, a.split, a.limit, a.model, a.samples), fn, runs, "rq2", a.workers)
    if "judge" in a.commands:
        rows = sorted(
            (
                r
                for r in load(runs)
                if r["model"] == STUDENT_MODEL
                and r["test"].get("work")
                and (r["p"] in ("P4", "P5") or r["cond"] == "mis")
            ),
            key=lambda r: r["uid"],
        )
        random.Random(0).shuffle(rows)
        run_units(rows[: a.judge_sample], judge_fn, OUT / f"{a.split}_judge.jsonl", "rq2-judge", a.workers)
    if "analyze" in a.commands:
        analyze(a.split, a.model)


if __name__ == "__main__":
    main()
