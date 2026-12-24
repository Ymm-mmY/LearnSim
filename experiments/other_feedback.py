"""Do the revision effects depend on who writes the feedback? (Appendix "Feedback from another model")

P4 of RQ2 with feedback written by another model family (data/feedback/feedback_claude.json; 65 test anchors, same
specification). The messages are checked with the same blind classifier as the original ones, and the effects are
computed on the anchors that pass.

Usage: python -m experiments.other_feedback check run analyze
"""

from collections import defaultdict

from experiments import common as C
from experiments import rq2
from learnsim import judge, make_student, questions
from learnsim.runner import load, run_units
from scripts.write_feedback import CHECK, SPEC

OUT = C.RUNS / "other_feedback"
KINDS = ["LS", "LS-W0", "LS-W2", "B-prompt", "B-mem", "B-cardprompt"]
CONDITIONS = ["generic", "misaligned", "targeted", "targeted+bare"]
MESSAGES = C.read(C.DATA / "feedback/feedback_claude.json")


def check_fn(u):
    qid, ftype = u["qid"], u["ftype"]
    prompt = CHECK.format(
        question=questions.render_question(qid),
        m=C.held_name(qid),
        msg=MESSAGES[qid][ftype],
        m2=questions.misconception(C.meta(qid)["contrast_misconception"])["name"],
    )
    d = judge.ask(prompt, "check|" + u["uid"])
    if not d:
        raise RuntimeError("the reply of the classifier contains no JSON")  # run again to retry
    return {**u, "ok": all(v is None or str(d.get(k, "")).lower().startswith(v) for k, v in SPEC[ftype].items())}


def fn(u):
    qid, (name, cards, _) = u["qid"], rq2.KINDS[u["kind"]]
    st = make_student(name, C.m0(qid, "S-mis"), "other|" + u["uid"], cards=cards)
    for ftype in u["cond"].split("+"):
        st.learn(C.fb_event(qid, ftype, message=MESSAGES[qid][ftype]))
    return {**u, "p": "P4", "test": C.ask(st, C.meta(qid)["iso_mis"], day=0)}


def analyze():
    ok = defaultdict(list)
    for r in load(OUT / "check.jsonl"):
        ok[r["qid"]].append(r["ok"])
    passing = {q for q, v in ok.items() if all(v)}
    cells = rq2.cells_of(r for r in load(OUT / "runs.jsonl") if r["qid"] in passing)
    res = {"anchors": len(passing)}
    print(len(passing), "of", len(ok), "anchors pass the check")
    for name, p, typ, args in rq2.EFFECTS:
        if p == "P4" and typ == "diff":
            res[name] = {k: rq2.effect(cells, p, typ, args, k) for k in KINDS}
            print(name + "\n  " + "  ".join(f"{k} {C.fmt(v, signed=True)}" for k, v in res[name].items()))
    C.save(res, OUT / "summary.json")


def main():
    a = C.parser(__doc__, "check", "run", "analyze").parse_args()
    qs = sorted(MESSAGES)[: a.limit]
    if "check" in a.commands:
        run_units(
            [{"uid": f"{q}|{t}", "qid": q, "ftype": t} for q in qs for t in ("bare", "targeted", "misaligned")],
            check_fn,
            OUT / "check.jsonl",
            "check",
            a.workers,
        )
    if "run" in a.commands:
        run_units(
            [
                {"uid": f"{q}|{k}|{c}|{s}", "qid": q, "kind": k, "cond": c, "sample": s}
                for q in qs
                for k in KINDS
                for c in CONDITIONS
                for s in range(2 if k.startswith("LS") else 1)
            ],
            fn,
            OUT / "runs.jsonl",
            "other-feedback",
            a.workers,
        )
    if "analyze" in a.commands:
        analyze()


if __name__ == "__main__":
    main()
