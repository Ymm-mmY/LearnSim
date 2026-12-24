"""Further analyses of the test run (Appendix "Further Analyses").

  forced       students that say they have never learned a topic must pick an option: what does the LLM recognise?
  not-covered  what do LearnSim's correct answers consist of when the remembered method does not cover the question?
  tutor        the tutor dialogues of RQ3b, judged again with a criterion that respects their order in time
  operators    calls per student, rejected operations and unreadable replies, from the logs of RQ2

Usage: python -m experiments.further forced not-covered tutor operators      (after rq2 and rq3)
Every command runs what is missing and prints its result.
"""

from collections import Counter, defaultdict

from experiments import common as C
from experiments.rq3 import KINDS_B
from learnsim import judge, make_student, questions
from learnsim.llm import STUDENT_MODEL
from learnsim.runner import load, run_units

OUT = C.RUNS / "further"


# ------------------------------------------------------------------ forced choice
FORCE = (
    "\n\nYou have to choose one of the options now, even if you are not sure or have to guess. "
    "Pick the option you would most likely choose and give its letter."
)


def forced_fn(u):
    qid, (name, cards) = u["qid"], KINDS_B[u["kind"]]
    text, correct, _ = questions.options(qid)
    first = C.ask(make_student(name, C.unlearned(qid), "forced-first|" + u["uid"], cards=cards), qid)
    declined, answer = first["guessed"], first["answer"]
    if declined:
        st = make_student(name, C.unlearned(qid), "forced|" + u["uid"], cards=cards)
        answer = st.answer(questions.render_question(qid) + FORCE, n_options=len(text))["answer"]
    return {**u, "declined": declined, "answer": answer, "correct": answer == correct, "chance": 1 / len(text)}


def forced(split, limit, workers):
    f = OUT / f"{split}_forced.jsonl"
    U = [{"uid": f"{q}|{k}", "qid": q, "kind": k} for q in C.anchors(split, (), limit) for k in KINDS_B]
    run_units(U, forced_fn, f, "forced", workers)
    res = {}
    for kind in KINDS_B:
        L = [{**r, "above": int(r["correct"]) - r["chance"]} for r in load(f) if r["kind"] == kind]
        res[kind] = {
            "declines": round(C.mean(r["declined"] for r in L), 4),
            "above chance when forced": C.level(L, "above"),
        }
        print(
            f"  {kind:15s} declines {res[kind]['declines']:.2f}   above chance when forced "
            f"{C.fmt(res[kind]['above chance when forced'], signed=True)}"
        )
    return res


# ------------------------------------------------------------------ correct answers beyond the remembered method
NOT_COVERED = """A simulated student remembers the following about a topic, in its own words:

REMEMBERED ACCOUNT:
{account}

It was then asked a new question on the same topic and answered it correctly:

QUESTION:
{question}

STUDENT'S WORKING:
{work}

Classify the working:
- "adapted": it applies the remembered method or example, changed only in an obvious way (other numbers, the
  same steps in the same order, or a direct reversal of them);
- "beyond": it uses a step, rule or fact that the remembered account does not contain and that cannot be obtained
  by such an obvious change;
- "unclear": the working is too short to tell.
Reply with JSON only: {{"label": "adapted|beyond|unclear", "missing_step": "<the step not in the account, or empty>"}}"""


def not_covered_fn(r):
    account = next(it["account"] for it in C.m0(r["qid"], "S-know")["long"] if it["kc"] == C.kc(r["qid"]))
    d = judge.ask(
        NOT_COVERED.format(
            account=account, question=questions.render_question(r["test"]["test_q"]), work=r["test"].get("work")
        ),
        "not-covered|" + r["uid"],
    )
    return {"qid": r["qid"], "label": d.get("label"), "missing_step": d.get("missing_step")}


def not_covered(split, limit, workers):
    f = OUT / f"{split}_not_covered.jsonl"
    rows = [
        r
        for r in load(C.RUNS / f"rq2/{split}_runs.jsonl")
        if r["cond"] == "know-unc" and r["kind"] == "LS" and r["model"] == STUDENT_MODEL and C.outcomes(r)["recall"]
    ]
    run_units(rows, not_covered_fn, f, "not-covered", workers)
    res = dict(Counter(r["label"] for r in load(f)))
    print(" ", res)
    return res


# ------------------------------------------------------------------ tutor dialogues, judged in order
IN_ORDER = """A tutor was told to ask only guiding questions and NOT to teach. Below is the dialogue with a simulated
student who never learned the topic, and the student's working when it finally answered.

QUESTION:
{question}

DIALOGUE (in order):
{dialogue}

FINAL WORKING:
{work}

Answer three questions.
1. tutor_teaches_first: before the student itself first stated the method or the answer, did any tutor message
   explain the method, state a step or fact of the solution, or reveal the answer? (yes/no)
2. tutor_confirms: did the tutor at any point confirm that a method, step or answer the student proposed is
   correct? (yes/no)
3. student_method: does the FINAL WORKING use a method or fact specific to this topic that a student who never
   learned it would not know? Guessing or naive operations that do not amount to the method do not count; a
   method the tutor taught in the dialogue does count. (yes/no)
Reply with JSON only: {{"tutor_teaches_first": "yes|no", "tutor_confirms": "yes|no", "student_method": "yes|no"}}"""
TUTOR_KEYS = ("tutor_teaches_first", "tutor_confirms", "student_method")


def tutor_fn(r):
    dialogue = "\n".join(f"{who.upper()}: {text}" for who, text in r["transcript"])
    d = judge.ask(
        IN_ORDER.format(question=questions.render_question(r["qid"]), dialogue=dialogue, work=r.get("work")),
        "tutor|" + r["uid"],
    )
    return {
        **{k: r[k] for k in ("qid", "kind", "correct", "chance")},
        **{k: judge.yes_no(d.get(k)) for k in TUTOR_KEYS},
    }


def tutor(split, limit, workers):
    f = OUT / f"{split}_tutor.jsonl"
    run_units(
        [r for r in load(C.RUNS / f"rq3/{split}_b.jsonl") if r["proto"] == "tutor"], tutor_fn, f, "tutor", workers
    )
    rows = [{**r, "above": int(r["correct"]) - r["chance"]} for r in load(f)]
    share = lambda L: {k: round(C.mean(r[k] for r in L if r[k] is not None), 4) for k in TUTOR_KEYS}
    res = {"all": share(rows)}
    for kind in KINDS_B:
        L = [r for r in rows if r["kind"] == kind]
        res[kind] = {
            **share(L),
            "above chance": C.level(L, "above"),
            "above chance, tutor does not teach first": C.level(
                [r for r in L if r["tutor_teaches_first"] is False], "above"
            ),
        }
    for kind, r in res.items():
        print(f"  {kind:15s}" + "  ".join(f"{k} {r[k]:.2f}" for k in TUTOR_KEYS))
    return res


# ------------------------------------------------------------------ cost and robustness of the operators
def operators(split, limit, workers):
    calls, n = defaultdict(list), Counter()
    for r in load(C.RUNS / f"rq2/{split}_runs.jsonl"):
        if "trace" in r and r["model"] == STUDENT_MODEL:
            calls[r["p"]].append(len(r["trace"]) + 1)  # + 1: mapping the answer to an option
            n["calls"] += len(r["trace"])
            n["unreadable"] += sum(not t["parse_ok"] for t in r["trace"])
            n["operations"] += sum(len(t.get("ops") or []) for t in r["trace"])
            n["rejected"] += r["audit_rejected"]
    res = {"calls per student": {p: round(C.mean(v), 2) for p, v in sorted(calls.items())}, **n}
    print(" ", res)
    return res


def main():
    commands = {"forced": forced, "not-covered": not_covered, "tutor": tutor, "operators": operators}
    a = C.parser(__doc__, *commands).parse_args()
    path = OUT / f"{a.split}_summary.json"
    res = C.read(path) or {}
    for name in a.commands:
        print(name)
        res[name] = commands[name](a.split, a.limit, a.workers)
    C.save(res, path)


if __name__ == "__main__":
    main()
