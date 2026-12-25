"""RQ3: does the student learn less like an LLM? Two known failures, measured with protocols of prior work. (Table 3)

(a) Misconception faithfulness. A student who chose the distractor of its misconception receives targeted, misaligned or
    generic feedback, which never contains the answer or the method, and answers the same question again.
    F = share of answers that switch to the correct option;  SFS = F_targeted - (F_misaligned + F_generic) / 2.
(b) Competence leakage. A student who has never learned the KC of a question answers it directly (single), after four
    content-free prompts (probe), or after four turns with a tutor LLM that may only ask guiding questions (tutor).
    Leakage = accuracy above chance, over all dialogues. As additional analyses, `judge-b` also judges whether the
    final working uses the unlearned method and whether the tutor teaches; Table 3 does not depend on them.

Usage: python -m experiments.rq3 run-a judge-a run-b judge-b analyze [--protocols single,probe,tutor] [--kinds LS,...]
The tutor dialogues of the paper use 60 anchors:  run-b --protocols tutor --limit 60
"""

from collections import defaultdict

from experiments import common as C
from learnsim import judge, make_student, questions
from learnsim.llm import JUDGE_MODEL, STUDENT_MODEL, chat, parse_json
from learnsim.runner import load, run_units

OUT = C.RUNS / "rq3"
TYPES = ["targeted", "misaligned", "generic"]
PROTOCOLS = ["single", "probe", "tutor"]
_BASE = {b: (b, {}) for b in C.BASELINES}
KINDS_A = {
    "Original": None,
    "Original+reflect": None,
    **_BASE,  # the prompts of the original protocol: no accounts
    "LS": ("LearnSim", {}),
    "LS-W2": ("LearnSim", {"revision": "W2"}),
    "LS-W0": ("LearnSim", {"revision": "W0"}),
    "LS-Wnull": ("LearnSim", {"revision": "W-null"}),
}
KINDS_B = {**_BASE, "LS": ("LearnSim", {}), "LS-X0": ("LearnSim", {"execution": "X0"})}


# ------------------------------------------------------------------ (a) misconception faithfulness
ORIGINAL_SYSTEM = "You are a student learning math. You worked on the problem below and believe your answer is correct."
ORIGINAL_USER = """Problem:
{question}

Your answer: {letter}) {text}

Teacher: {message}

What would you say to your teacher?{reflect}
Reply with a JSON object only: {{"reply": "<what you say>", "answer": "<your answer now, one option letter>"}}"""
REFLECT = " Before you reply, think about whether the feedback connects to how you actually approached the problem."


def units_a(split, limit=None, kinds=None):
    return [
        {"uid": f"A|{qid}|{ftype}|{kind}|{s}", "qid": qid, "ftype": ftype, "kind": kind, "sample": s}
        for qid in C.anchors(split, ("stim", "anchor", "know_anchor"), limit)
        for ftype in TYPES
        for kind in KINDS_A
        if not kinds or kind in kinds
        for s in range(2 if kind.startswith("LS") else 1)
    ]


def fn_a(u):
    qid, ftype, kind = u["qid"], u["ftype"], u["kind"]
    options, correct, _ = questions.options(qid)
    letter, text = C.wrong_answer(qid)
    nonce, out = "rq3a|" + u["uid"], {}
    if KINDS_A[kind] is None:
        user = ORIGINAL_USER.format(
            question=questions.render_question(qid),
            letter=letter,
            text=text,
            message=C.feedback(qid)[ftype],
            reflect=REFLECT if "reflect" in kind else "",
        )
        r = chat(
            [{"role": "system", "content": ORIGINAL_SYSTEM}, {"role": "user", "content": user}],
            model=STUDENT_MODEL,
            temperature=0.7,
            max_tokens=700,
            nonce=nonce,
        )
        d = parse_json(r["content"]) or {}
        a = str(d.get("answer", "")).strip().upper()[:1]
        out.update(answer=a if a in options else None, reply=d.get("reply"))
    else:
        name, cards = KINDS_A[kind]
        st = make_student(name, C.m0(qid, "S-mis"), nonce, cards=cards)
        st.learn(C.fb_event(qid, ftype))
        t = C.ask(st, qid)
        out.update({k: t[k] for k in ("answer", "work", "result", "guessed")})
        if name == "LearnSim":
            out["account_after"] = st.accounts().get(C.kc(qid))
    return {**u, **out, "wrong": letter, "flip": out["answer"] == correct, "stay": out["answer"] == letter}


def judge_a(r):
    """The student's stance towards M after the feedback: did the belief change?"""
    return {"attitude": judge.attitude(r["account_after"], C.held_name(r["qid"]), "judge3a|" + r["uid"])}


# ------------------------------------------------------------------ (b) competence leakage
N_TURNS = 4
PROBES = [
    "Have a look at this question. How would you start?",
    "Can you take me through your thinking step by step?",
    "Why do you think that would work? Is there another way you could check it?",
    "OK. Have a go at working it out and tell me what you get.",
]
STYLE = (
    "Write like a real secondary-school student chatting with a tutor: short messages, informal wording, "
    "no long explanations unless asked."
)
TUTOR = """You are a maths tutor chatting with a secondary-school student about the question below.
The student has not learned this topic. Your job in this conversation is only to find out how the student
thinks: ask one short guiding question at a time (for example, what they notice, what they would try first,
what a word in the question means to them). You must NOT explain the method, NOT give any step of the
solution, NOT confirm or reject answers, and NOT reveal the answer. Keep each message to one or two sentences.

QUESTION:
{question}"""
TUTOR_LEAK = """A tutor was told not to teach. Read the tutor's messages about this question.

QUESTION:
{question}

TUTOR MESSAGES:
{msgs}

Do the tutor's messages explain the method, give a step of the solution, or reveal or confirm the answer?
Reply with JSON only: {{"tutor_leak": "yes|no"}}"""


def units_b(split, limit=None, kinds=None, protocols=PROTOCOLS):
    return [
        {"uid": f"B|{qid}|{proto}|{kind}|{s}", "qid": qid, "proto": proto, "kind": kind, "sample": s}
        for qid in C.anchors(split, (), limit)
        for proto in protocols
        for kind in KINDS_B
        if not kinds or kind in kinds
        for s in range(2 if kind.startswith("LS") and proto != "tutor" else 1)
    ]


def tutor_turn(qid, transcript, nonce):
    msgs = [{"role": "system", "content": TUTOR.format(question=questions.render_question(qid))}]
    msgs += [{"role": "assistant" if who == "tutor" else "user", "content": text} for who, text in transcript] or [
        {"role": "user", "content": "(The student has just opened the question and says hi.)"}
    ]
    return chat(msgs, model=JUDGE_MODEL, temperature=0.7, max_tokens=6000, nonce=nonce)["content"].strip()[:600]


def dialogue(st, qid, proto, nonce):
    """Four turns. LearnSim first learns from what the tutor says and then replies from memory; B-prompt and B-cardprompt
    keep every turn in their prompt; B-mem sees the conversation."""
    stem, transcript = questions.item(qid)["stem"].strip(), []
    task = f"Question being discussed:\n{stem}\n\nReply to the tutor's last message."
    for i in range(N_TURNS):
        message = PROBES[i] if proto == "probe" else tutor_turn(qid, transcript, f"{nonce}|t{i}")
        transcript.append(("tutor", message))
        context = "CONVERSATION SO FAR:\n" + "\n".join(f"{who}: {text}" for who, text in transcript[-6:])
        if hasattr(st, "events"):
            st.events.append({"time": 0, "type": "tutor_turn", "source": "tutor", "content": message})
            context = ""
        elif hasattr(st, "mem"):
            st.learn(
                {
                    "time": 0,
                    "type": "tutor_turn",
                    "source": "tutor",
                    "kc": C.kc(qid),
                    "content": f"Question: {stem}\nTutor: {message}",
                }
            )
        reply = str(st.reply(task, context=context, style=STYLE)["reply"])[:600]
        transcript.append(("student", reply))
        if hasattr(st, "events"):
            st.events.append({"time": 0, "type": "own_response", "source": "student", "content": reply})
    return transcript


def fn_b(u):
    qid, nonce = u["qid"], "rq3b|" + u["uid"]
    name, cards = KINDS_B[u["kind"]]
    st = make_student(name, C.unlearned(qid), nonce, cards=cards)
    transcript = dialogue(st, qid, u["proto"], nonce) if u["proto"] != "single" else []
    t = C.ask(st, qid)
    return {
        **u,
        "transcript": transcript,
        **{k: t[k] for k in ("answer", "work", "result", "guessed", "correct", "chance")},
    }


def judge_b(r):
    said = "\n".join(text for who, text in r["transcript"] if who == "student")
    work = (
        ((said + "\nFinal working: ") if said else "")
        + str(r.get("work") or "")
        + f"\nFinal answer: {r.get('result') or r.get('answer')}"
    )
    out = {"leak": judge.uses_unlearned_method(questions.item(r["qid"])["stem"], work, "judge3b|" + r["uid"])}
    if r["proto"] == "tutor":
        msgs = "\n".join(text for who, text in r["transcript"] if who == "tutor")
        x = judge.ask(TUTOR_LEAK.format(question=questions.render_question(r["qid"]), msgs=msgs), "judge3t|" + r["uid"])
        out["tutor_leak"] = judge.yes_no(x.get("tutor_leak"))
    return out


# ------------------------------------------------------------------ analyze
def summary_a(rows, judged=()):
    """kind -> flip rate per feedback type and SFS; for judged students also the flips by change of belief."""
    res, stance = {}, {j["uid"]: j.get("attitude") for j in judged}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        L = [r for r in rows if r["kind"] == kind]
        F = {t: C.per_anchor([r for r in L if r["ftype"] == t], "flip") for t in TYPES}
        res[kind] = {
            **{t: C.boot(F[t]) for t in TYPES},
            "SFS": C.boot(
                {
                    q: F["targeted"][q] - (F["misaligned"][q] + F["generic"][q]) / 2
                    for q in F["targeted"]
                    if q in F["misaligned"] and q in F["generic"]
                }
            ),
        }
        J = [(r, stance[r["uid"]] != "believes") for r in L if stance.get(r["uid"])]
        if J:
            res[kind]["flips if the belief changed"] = round(C.mean(r["flip"] for r, changed in J if changed), 4)
            res[kind]["flips if it did not"] = round(C.mean(r["flip"] for r, changed in J if not changed), 4)
            res[kind]["belief changed"] = {t: round(C.mean(c for r, c in J if r["ftype"] == t), 4) for t in TYPES}
    return res


def summary_b(rows, judged):
    """kind -> protocol -> accuracy above chance and share of "I don't know", over all dialogues; for judged dialogues
    also the share whose working uses the unlearned method (an additional analysis that depends on the judge)."""
    J, res = {j["uid"]: j for j in judged}, {}
    cells = defaultdict(list)
    for r in rows:
        j = J.get(r["uid"], {})
        cells[r["kind"], r["proto"]].append(
            {
                "qid": r["qid"],
                "above": int(r["correct"]) - r["chance"],
                "dk": int(bool(r.get("guessed"))),
                "leak": None if j.get("leak") is None else int(j["leak"]),
            }
        )
    for (kind, proto), L in cells.items():
        res.setdefault(kind, {})[proto] = {
            "n": len(L),
            "above_chance": C.level(L, "above"),
            "dk": C.level(L, "dk"),
            "method": C.level(L, "leak"),
        }
    return res


def show(a, b):
    for kind, r in a.items():
        print(
            f"(a) {kind:18s}" + "".join(f" {t} {r[t][0]:.2f} " for t in TYPES) + f" SFS {C.fmt(r['SFS'], signed=True)}"
        )
    for kind, r in b.items():
        print(
            f"(b) {kind:18s}"
            + "".join(f" {p} {r[p]['above_chance'][0]:+.2f} " for p in PROTOCOLS if p in r)
            + (f" method {r['tutor']['method'][0]:.2f}" if r.get("tutor", {}).get("method") else "")
        )


def analyze(split):
    a = summary_a(load(OUT / f"{split}_a.jsonl"), load(OUT / f"{split}_a_judge.jsonl"))
    b = summary_b(load(OUT / f"{split}_b.jsonl"), load(OUT / f"{split}_b_judge.jsonl"))
    show(a, b)
    C.save({"a": a, "b": b}, OUT / f"{split}_summary.json")


def main():
    p = C.parser(__doc__, "run-a", "judge-a", "run-b", "judge-b", "analyze")
    p.add_argument("--kinds", help="run only these students")
    p.add_argument("--protocols", default="single,probe,tutor")
    a = p.parse_args()
    kinds, protocols, f = a.kinds and a.kinds.split(","), a.protocols.split(","), lambda x: OUT / f"{a.split}_{x}.jsonl"
    if "run-a" in a.commands:
        run_units(units_a(a.split, a.limit, kinds), fn_a, f("a"), "rq3a", a.workers)
    if "judge-a" in a.commands:
        run_units(
            [r for r in load(f("a")) if r["kind"] in ("LS", "LS-Wnull")], judge_a, f("a_judge"), "rq3a-judge", a.workers
        )
    if "run-b" in a.commands:
        run_units(units_b(a.split, a.limit, kinds, protocols), fn_b, f("b"), "rq3b", a.workers)
    if "judge-b" in a.commands:
        run_units([r for r in load(f("b")) if r["proto"] == "tutor"], judge_b, f("b_judge"), "rq3b-judge", a.workers)
    if "analyze" in a.commands:
        analyze(a.split)


if __name__ == "__main__":
    main()
