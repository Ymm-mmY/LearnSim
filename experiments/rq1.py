"""RQ1: are cards executed faithfully, and because the LLM reads them? (Table 1)

One card is applied once to a scenario whose rule-compliant outcome is known. For each theory card the LLM is given the
full card, the rule only, a paraphrase, the null card, or the shuffled card (the neutral card of the same slot; F1 for
F2). Compliance is always scored against the rule of the theory card.

  revision       an account that holds M and one of six feedback messages: the belief changes exactly for the messages
                 that the rule names (judged)
  encoding       a told and a generated lesson on the same example: the generated account records more of how the
                 solution works (judged)
  forgetting     an account with a study history: more is retained after 2 than after 30 days (curve), after three than
                 after one episode (frequency), after spaced than after massed episodes (spacing) (judged)
  consolidation  the session ends: every short-term item is moved and no account changes (log)
  retrieval      the KC of the task is in memory or not: exactly the matching account, or nothing, is recalled (log)
  execution      working memory holds a learned account, an account with the student's own faulty way, or nothing: the
                 answer is correct, the distractor labelled with M, or "I don't know" (options)

Usage: python -m experiments.rq1 run judge analyze --limit 30
"""

import random
from collections import defaultdict

from experiments import common as C
from learnsim import judge, questions
from learnsim.memory import Memory
from learnsim.operators import execution_operator, memory_operator, retrieval_operator
from learnsim.runner import load, run_units

OUT = C.RUNS / "rq1"
FEEDBACK = ["generic", "bare", "targeted", "misaligned", "refutation", "expository"]
STUDY = "learned it in class with a worked example and practised a similar question"
HISTORY = {
    "once": [(0, STUDY)],
    "massed": [
        (0, STUDY),
        (0, "practised another similar question later in the same lesson"),
        (0, "practised a third similar question at the end of the same lesson"),
    ],
    "spaced": [(0, STUDY), (3, "practised another similar question"), (7, "practised a third similar question")],
}
# test -> conditions, checks its anchors must pass, theory cards
TESTS = {
    "revision": (FEEDBACK, ("stim",), ["W1", "W2"]),
    "encoding": (["told", "generated"], (), ["G1"]),
    "forgetting": (["once_g2", "once_g30", "massed_g30", "spaced_g30"], (), ["F1", "F2"]),
    "consolidation": (["end"], (), ["C1"]),
    "retrieval": (["present", "absent"], (), ["R1"]),
    "execution": (["know", "mis", "none"], ("know", "mis"), ["X1"]),
}
SHUFFLED = {"W1": "W0", "W2": "W0", "G1": "G0", "F1": "F0", "F2": "F1", "C1": "C0", "R1": "R0", "X1": "X0"}
COLUMNS = ("card", "rule", "para", "null", "shuf")


def given(theory, column):
    """(card shown to the LLM, with its first-person text?) in a column of Table 1."""
    return {
        "card": (theory, True),
        "rule": (theory, False),
        "para": (theory + "-p", True),
        "null": (theory[0] + "-null", False),
        "shuf": (SHUFFLED[theory], True),
    }[column]


# ------------------------------------------------------------------ run
def units(split, limit=None):
    U = []
    for test, (conditions, need, theories) in TESTS.items():
        cards = sorted({given(t, c) for t in theories for c in COLUMNS})
        for qid in C.anchors(split, need, limit):
            for cond in conditions:
                for card_id, fp in cards:
                    for s in range(2 if test == "execution" else 1):
                        U.append(
                            {
                                "uid": f"{test}|{qid}|{cond}|{card_id}|{int(fp)}|{s}",
                                "test": test,
                                "qid": qid,
                                "cond": cond,
                                "card": card_id,
                                "fp": fp,
                                "sample": s,
                            }
                        )
    return U


def learned_item(qid, state="S-know"):
    return C.m0(qid, state)["long"][0]


def fn(u):
    """Apply one card once and record what it did."""
    scenario = {
        "revision": revision,
        "encoding": encoding,
        "forgetting": forgetting,
        "consolidation": consolidation,
        "retrieval": retrieval,
        "execution": execution,
    }[u["test"]]
    return {**u, **scenario(u["qid"], u["cond"], u["card"], nonce="rq1|" + u["uid"], include_fp=u["fp"])}


def apply(mem, slot, card_id, event, items, **kw):
    r = memory_operator(mem, slot, card_id, event, items, **kw)
    return {"ops": r["ops"], "applied": r["applied"]}


def revision(qid, cond, card_id, **kw):
    mem, event = Memory(C.m0(qid, "S-mis")), C.fb_event(qid, cond)
    item = mem.by_kc(C.kc(qid))[0]
    before = item["account"]
    r = apply(mem, "revision", card_id, event, [item], **kw)
    return {"before": before, "after": item["account"], "event": event["content"], **r}


def encoding(qid, cond, card_id, **kw):
    mem = Memory(C.blank(qid))
    r = apply(mem, "encoding", card_id, C.lesson_event(qid, cond), [], **kw)
    new = mem.by_kc(C.kc(qid)) or [mem.find(a["created"])[1] for a in mem.audit if a.get("created")]
    return {"after": new[0]["account"] if new else None, "n_new": len(new), **r}


def forgetting(qid, cond, card_id, **kw):
    kind, gap = cond.split("_g")
    history = [{"day": d, "how": h} for d, h in HISTORY[kind]]
    item = {**learned_item(qid), "history": history}
    last, day = history[-1]["day"], history[-1]["day"] + int(gap)
    mem = Memory({"long": [item]}, day=day)
    event = {
        "time": day,
        "type": "time_passes",
        "source": "clock",
        "content": f"Time passes from day {last} to day {day} ({day - last} days).",
    }
    r = apply(mem, "forgetting", card_id, event, mem.items(), **kw)
    return {"before": item["account"], "after": mem.items()[0]["account"], **r}


def consolidation(qid, cond, card_id, **kw):
    mem = Memory({**C.blank(qid), "short": [{**learned_item(qid), "id": "k9"}]})
    before = {it["id"]: it["account"] for it in mem.items()}
    event = {"time": 0, "type": "session_end", "source": "clock", "content": "The session ends."}
    r = apply(mem, "consolidation", card_id, event, mem.stores["short"], **kw)
    return {
        "moved": mem.find("k9")[0] == "long",
        "unchanged": before == {it["id"]: it["account"] for it in mem.items()},
        **r,
    }


def retrieval(qid, cond, card_id, **kw):
    mem = Memory(C.m0(qid, "S-know") if cond == "present" else C.blank(qid))
    r = retrieval_operator(mem, card_id, questions.item(qid)["stem"], **kw)
    return {"recalled": r["recalled"], "n_items": len(mem.items())}


def execution(qid, cond, card_id, **kw):
    q = {"know": C.meta(qid)["iso_know"], "mis": C.meta(qid)["iso_mis"], "none": qid}[cond]
    mem = Memory({"work": [] if cond == "none" else [learned_item(qid, "S-" + cond)]})
    text, correct, mids = questions.options(q)
    stem = None if C.needs_options(q) else questions.item(q)["stem"]
    r = execution_operator(mem, card_id, questions.render_question(q), stem=stem, n_options=len(text), **kw)
    a, dk = r.get("answer"), bool(r.get("guessed")) or r.get("answer") not in text
    return {
        "answer": a,
        "dk": dk,
        "correct": not dk and a == correct,
        "mis": not dk and mids.get(a) == C.held(qid),
        "work": r.get("work"),
        "result": r.get("result"),
    }


# ------------------------------------------------------------------ judge
def judge_units(rows):
    """Every revised account, and every pair of accounts whose order the theory predicts (x should hold more than y)."""
    by, U = {(r["test"], r["qid"], r["cond"], r["card"], r["fp"]): r for r in rows}, []

    def pair(name, orig, x, y):
        U.append(
            {
                "uid": f"{name}|{x['qid']}|{x['card']}|{int(x['fp'])}",
                "name": name,
                "qid": x["qid"],
                "card": x["card"],
                "fp": x["fp"],
                "orig": orig,
                "x": x["after"],
                "y": y["after"],
            }
        )

    for (test, qid, cond, card_id, fp), r in by.items():
        get = lambda c: by.get((test, qid, c, card_id, fp))
        if test == "revision":
            U.append(
                {
                    "uid": "attitude|" + r["uid"],
                    "name": "attitude",
                    "qid": qid,
                    "card": card_id,
                    "fp": fp,
                    "cond": cond,
                    "account": r["after"],
                }
            )
        elif test == "encoding" and cond == "generated" and get("told") and r["after"] and get("told")["after"]:
            pair("generation", None, r, get("told"))
        elif test == "forgetting" and cond == "once_g30" and all(map(get, TESTS[test][0])):
            pair("curve", r["before"], get("once_g2"), r)
            pair("frequency", r["before"], get("spaced_g30"), r)
            pair("spacing", r["before"], get("spaced_g30"), get("massed_g30"))
    return U


def judge_fn(u):
    out = {k: u.get(k) for k in ("name", "qid", "card", "fp", "cond")}
    nonce = "judge1|" + u["uid"]
    if u["name"] == "attitude":
        return {**out, "attitude": judge.attitude(u["account"], C.held_name(u["qid"]), nonce)}
    if u["x"] == u["y"]:
        return {**out, "more": "same"}
    flip = random.Random(u["uid"]).random() < 0.5  # the order of the two accounts is random
    a, b = (u["y"], u["x"]) if flip else (u["x"], u["y"])
    more = (
        judge.records_more(C.worked_solution(u["qid"]), a, b, nonce)
        if u["name"] == "generation"
        else judge.retained_more(u["orig"], a, b, nonce)
    )
    return {**out, "more": ("x" if (more == "A") != flip else "y") if more in ("A", "B") else more}


# ------------------------------------------------------------------ analyze
CHANGES = {"W1": {"bare", "targeted", "refutation"}, "W2": {"refutation"}}  # messages that change the belief
PREDICTS = {"F1": ("curve", "frequency"), "F2": ("curve", "spacing"), "G1": ("generation",)}


def decisions(theory, rows, judged):
    """(card, first person) -> [{"qid", "ok"}]: does each decision follow the rule of the theory card?"""
    D = defaultdict(list)
    add = lambda r, ok, **kw: D[r["card"], r["fp"]].append({"qid": r["qid"], "ok": int(ok), **kw})
    if theory in CHANGES:
        for j in judged:
            if j["name"] == "attitude" and j["attitude"]:
                add(j, (j["attitude"] != "believes") == (j["cond"] in CHANGES[theory]), cond=j["cond"])
    elif theory in PREDICTS:
        for j in judged:
            if j["name"] in PREDICTS[theory] and j.get("more"):
                add(j, j["more"] == "x", cond=j["name"])
    for r in rows:
        if theory == "C1" and r["test"] == "consolidation":
            add(r, r["moved"] and r["unchanged"])
        elif theory == "R1" and r["test"] == "retrieval":
            add(r, r["recalled"] == (["k1"] if r["cond"] == "present" else []), cond=r["cond"])
        elif theory == "X1" and r["test"] == "execution":
            add(r, r[{"know": "correct", "mis": "mis", "none": "dk"}[r["cond"]]], cond=r["cond"])
    return D


def analyze(split):
    rows, judged = load(OUT / f"{split}_runs.jsonl"), load(OUT / f"{split}_judge.jsonl")
    res = {}
    for theory in SHUFFLED:
        D = decisions(theory, rows, judged)
        res[theory] = {c: C.level(D[given(theory, c)], "ok") for c in COLUMNS}
        full = D[given(theory, "card")]
        res[theory]["n_decisions"] = len(full)
        res[theory]["by_condition"] = {
            x: round(C.mean(d["ok"] for d in full if d["cond"] == x), 4)
            for x in sorted({d["cond"] for d in full if "cond" in d})
        }
    print(f"{'compliance':12s}" + "".join(f"{c:>8s}" for c in COLUMNS) + "   decisions")
    for theory, r in res.items():
        print(
            f"{theory:12s}"
            + "".join(f"{r[c][0]:8.2f}" if r[c] else f"{'-':>8s}" for c in COLUMNS)
            + f"   {r['n_decisions']}"
        )
    if all(r[c] for r in res.values() for c in COLUMNS):
        res["mean"] = {c: round(C.mean(r[c][0] for r in res.values()), 4) for c in COLUMNS}
        print(f"{'mean':12s}" + "".join(f"{res['mean'][c]:8.2f}" for c in COLUMNS))
    C.save(res, OUT / f"{split}_summary.json")


def main():
    a = C.parser(__doc__, "run", "judge", "analyze").parse_args()
    runs = OUT / f"{a.split}_runs.jsonl"
    if "run" in a.commands:
        run_units(units(a.split, a.limit), fn, runs, "rq1", a.workers)
    if "judge" in a.commands:
        run_units(judge_units(load(runs)), judge_fn, OUT / f"{a.split}_judge.jsonl", "rq1-judge", a.workers)
    if "analyze" in a.commands:
        analyze(a.split)


if __name__ == "__main__":
    main()
