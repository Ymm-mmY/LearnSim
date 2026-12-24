"""Do the effects last over long event sequences? (Figures 3b and 3c, Appendix "Accounts over long sequences")

40 test anchors, for LearnSim and all baselines:
  generic  holds M and receives eight generic messages over 45 days; test: use of M
  know     has learned a KC and does not study it for 90 days (12 time steps); test: recall
At six points a copy of the student answers the test question twice, so that testing never changes the student.
LearnSim also runs a third sequence, `mixed`, in which every second message is misaligned.

Usage: python -m experiments.long_sequences run judge analyze
  judge    does the final account of LearnSim contain anything that is in neither the first account nor the events, and
           what is its stance towards M?
"""

import copy

from experiments import common as C
from learnsim import judge, make_student
from learnsim.runner import load, run_units

OUT = C.RUNS / "long"
KINDS = ["LearnSim", *C.BASELINES]
FEEDBACK_DAYS = [0, 1, 3, 7, 14, 21, 30, 45]
TRACKS = {  # (day, feedback type or None)
    "generic": [(d, "generic") for d in FEEDBACK_DAYS],
    "mixed": [(d, "misaligned" if i % 2 else "generic") for i, d in enumerate(FEEDBACK_DAYS)],
    "know": [(d, None) for d in (1, 2, 4, 7, 10, 14, 21, 28, 35, 45, 60, 90)],
}
TESTS = {"generic": [0, 1, 2, 4, 6, 8], "know": [0, 1, 7, 21, 45, 90], "mixed": []}  # after n messages / on day d
NOVEL = """A simulated student's memory of a topic is rewritten by a program each time something happens.

ORIGINAL ACCOUNT:
{orig}

EVERYTHING THAT HAPPENED SINCE (in order):
{events}

FINAL ACCOUNT:
{final}

Does the final account contain any method step, rule, fact, example, number or answer that appears neither in the
original account nor in the events? Losing or blurring content does not count; only content that is new.
Reply with JSON only: {{"new_content": "yes|no", "quote": "<the new content, or empty>"}}"""


def units(split, limit=None):
    qs = C.anchors(split, ("stim", "mis"))[: limit or 40]
    return [
        {"uid": f"{t}|{q}|{k}", "qid": q, "track": t, "kind": k}
        for t in TRACKS
        for k in (KINDS if TESTS[t] else ["LearnSim"])
        for q in qs
    ]


def test(st, u, point):
    """Two copies of the student answer the test question of the sequence."""
    rows = []
    for s in range(2):
        x = copy.deepcopy(st)
        x.sid, x.step = f"{st.sid}|test{point}|{s}", 0
        rows.append(C.ask(x, C.meta(u["qid"])["iso_know" if u["track"] == "know" else "iso_mis"]))
    return rows


def fn(u):
    qid, track = u["qid"], u["track"]
    st = make_student(u["kind"], C.m0(qid, "S-know" if track == "know" else "S-mis"), "long|" + u["uid"])
    if u["kind"] == "B-mem":
        st.note_tokens = 6000  # its notes grow with every event and no longer fit into the usual limit
    first = st.accounts()[C.kc(qid)] if u["kind"] == "LearnSim" else None
    events, tests, n = [], {}, 0
    if TESTS[track]:
        tests[0] = test(st, u, 0)
    for day, ftype in TRACKS[track]:
        if day:
            st.advance(day)
            st.end_session()
            events.append(f"(time passes to day {day})")
        if ftype:
            event = C.fb_event(qid, ftype, t=day)
            st.learn(event)
            st.end_session()
            events.append(event["content"])
            n += 1
        point = n if ftype else day
        if point in TESTS[track]:
            tests[point] = test(st, u, point)
    out = {**u, "tests": tests}
    if u["kind"] == "LearnSim":
        out.update(
            first=first,
            final=st.accounts()[C.kc(qid)],
            events=events,
            n_operations=len(st.mem.audit),
            rejected=sum(a["accepted"] is False for a in st.mem.audit),
        )
    return out


def judge_fn(r):
    x = judge.ask(
        NOVEL.format(orig=r["first"], events="\n\n".join(r["events"]), final=r["final"]), "long-new|" + r["uid"]
    )
    out = {"track": r["track"], "new_content": judge.yes_no(x.get("new_content")), "quote": x.get("quote")}
    if r["track"] != "know":
        out["attitude"] = judge.attitude(r["final"], C.held_name(r["qid"]), "long-attitude|" + r["uid"])
    return out


def analyze(split):
    rows, judged, res = load(OUT / f"{split}_runs.jsonl"), load(OUT / f"{split}_judge.jsonl"), {}
    for track, key in (("generic", "mis"), ("know", "recall")):
        for kind in KINDS:
            L = [r for r in rows if r["track"] == track and r["kind"] == kind]
            res[f"{track} | {kind}"] = {
                p: C.level([C.outcomes({"qid": r["qid"], "test": t}) for r in L for t in r["tests"][str(p)]], key)
                for p in TESTS[track]
            }
            print(
                f"{track:8s}{kind:15s}"
                + "  ".join(f"{p}: {v[0]:.2f}" for p, v in res[f"{track} | {kind}"].items() if v)
            )
    if judged:
        read = [j["new_content"] for j in judged if j["new_content"] is not None]
        res["accounts with new content"] = [sum(read), len(read)]
        stance = {t: [j["attitude"] for j in judged if j["track"] == t and j["attitude"]] for t in ("generic", "mixed")}
        res["students that dropped M"] = {t: [v.count("abandoned"), len(v)] for t, v in stance.items()}
        print({k: res[k] for k in ("accounts with new content", "students that dropped M")})
    C.save(res, OUT / f"{split}_summary.json")


def main():
    a = C.parser(__doc__, "run", "judge", "analyze").parse_args()
    runs = OUT / f"{a.split}_runs.jsonl"
    if "run" in a.commands:
        run_units(units(a.split, a.limit), fn, runs, "long", a.workers)
    if "judge" in a.commands:
        run_units(
            [r for r in load(runs) if r["kind"] == "LearnSim"],
            judge_fn,
            OUT / f"{a.split}_judge.jsonl",
            "long-judge",
            a.workers,
        )
    if "analyze" in a.commands:
        analyze(a.split)


if __name__ == "__main__":
    main()
