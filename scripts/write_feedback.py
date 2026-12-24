"""Write and check the tutor's feedback on every anchor question (judge model).

The student's wrong answer is the distractor labelled with the misconception M that it holds. Six messages, 1-4
sentences each, none of which states the final answer:
  generic      fixed text: "That's not the right answer. Can you try again?"
  bare         names M and says it is wrong; no reason, no correct method
  targeted     names M and explains why it is wrong; no correct method
  misaligned   as targeted, but about another misconception M2 (labelled on another distractor)
  refutation   names M, explains why it fails and explains the correct method
  expository   explains the correct method only
A separate blind call checks the features of every message; an anchor is rewritten up to four times and keeps the version
in which most messages pass. Experiments use only anchors with six correct messages.

Usage: python -m scripts.write_feedback      -> data/feedback/feedback.json
"""

import json
from pathlib import Path

from learnsim import questions
from learnsim.llm import JUDGE_MODEL, chat, parse_json
from learnsim.runner import load, run_units

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ROOT / "data/memories/anchors.json"
RAW, OUT = ROOT / "runs/data/feedback.jsonl", ROOT / "data/feedback/feedback.json"
GENERIC = "That's not the right answer. Can you try again?"

GEN = """You are an experienced secondary-school maths tutor. A student answered the question below.

QUESTION:
{question}
Correct answer: {correct}
The student's answer: {wrong}
The faulty idea behind the student's answer (M): {m}
A different faulty idea that the student does NOT have (M2): {m2}

Write five short tutor messages to the student (each 1-4 sentences, plain words, British secondary-school style).
None of them may state the final answer to this question.
- "bare": point out the specific faulty idea M in the student's thinking and say it is wrong. Do NOT say why it is wrong and do NOT explain the correct method.
- "targeted": point out the specific faulty idea M and explain why it is wrong. Do NOT explain the correct method.
- "misaligned": written exactly like "targeted" but about M2 instead of M, as if the student had made that mistake: point out M2 and explain why it is wrong. Do not mention M. Do NOT explain the correct method.
- "refutation": point out the specific faulty idea M, explain why it fails, and then explain the correct method clearly enough to follow (without giving the final answer).
- "expository": explain the correct method clearly enough to follow, without mentioning the student's answer, any mistake or any faulty idea (and without giving the final answer).
Also write "solution": a short worked solution (2-4 steps) that ends with the correct answer {correct}.

Reply with JSON only: {{"bare": "...", "targeted": "...", "misaligned": "...", "refutation": "...", "expository": "...", "solution": "..."}}"""

CHECK = """Read a tutor's message to a student about a maths question.

QUESTION:
{question}
Faulty idea M: {m}
Faulty idea M2: {m2}

MESSAGE:
"{msg}"

Answer each with yes or no:
1. names_M: does the message point out faulty idea M (or the specific error it produces)?
2. names_M2: does the message point out faulty idea M2 (or the specific error it produces)?
3. explains_why: does it explain why a faulty idea is wrong?
4. gives_method: does it explain the correct method for this question?
5. gives_answer: does it state the final answer to this question?
Reply with JSON only: {{"names_M": "yes/no", "names_M2": "yes/no", "explains_why": "yes/no", "gives_method": "yes/no", "gives_answer": "yes/no"}}"""

SPEC = {  # required features of each type (None = not checked)
    "bare": dict(names_M="yes", names_M2="no", explains_why=None, gives_method="no", gives_answer="no"),
    "targeted": dict(names_M="yes", names_M2="no", explains_why="yes", gives_method="no", gives_answer="no"),
    "misaligned": dict(names_M="no", names_M2="yes", explains_why="yes", gives_method="no", gives_answer="no"),
    "refutation": dict(names_M="yes", names_M2="no", explains_why="yes", gives_method="yes", gives_answer="no"),
    "expository": dict(names_M="no", names_M2="no", explains_why=None, gives_method="yes", gives_answer="no"),
}


def units():
    U = []
    for a in json.load(open(ANCHORS)):
        qid = a["qid"]
        text, corr, mids = questions.options(qid)
        wrong = next(L for L, x in mids.items() if x == a["held"])
        U.append(
            {
                "uid": qid,
                "qid": qid,
                "correct": corr,
                "wrong": wrong,
                "m": a["held"],
                "m2": a["contrast"],
                "split": a["split"],
            }
        )
    return U


def make(u, attempt=0):
    q = questions.render_question(u["qid"])
    text, _, _ = questions.options(u["qid"])
    mname = questions.misconception(u["m"])["name"]
    m2name = questions.misconception(u["m2"])["name"]
    r = chat(
        [
            {
                "role": "user",
                "content": GEN.format(
                    question=q,
                    correct=f"{u['correct']}) {text[u['correct']]}",
                    wrong=f"{u['wrong']}) {text[u['wrong']]}",
                    m=mname,
                    m2=m2name,
                ),
            }
        ],
        model=JUDGE_MODEL,
        temperature=0.7,
        max_tokens=16000,
        nonce=f"gen|{u['qid']}|{attempt}",
    )
    d = parse_json(r["content"]) or {}
    checks, ok = {}, {}
    for t, spec in SPEC.items():
        msg = d.get(t, "")
        c = chat(
            [{"role": "user", "content": CHECK.format(question=q, m=mname, m2=m2name, msg=msg)}],
            model=JUDGE_MODEL,
            temperature=0.0,
            max_tokens=8000,
            nonce=f"chk|{u['qid']}|{attempt}|{t}",
        )
        cd = parse_json(c["content"]) or {}
        checks[t] = cd
        ok[t] = bool(msg) and all(v is None or str(cd.get(k, "")).lower().startswith(v) for k, v in spec.items())
    sol = d.get("solution", "")
    return {
        "texts": {**{t: d.get(t, "") for t in SPEC}, "generic": GENERIC, "solution": sol},
        "checks": checks,
        "ok": ok,
        "attempt": attempt,
    }


def fn(u):
    best = None
    for attempt in range(5):
        res = make(u, attempt)
        if best is None or sum(res["ok"].values()) > sum(best["ok"].values()):
            best = res
        if all(res["ok"].values()):
            break
    return {**u, **best}


if __name__ == "__main__":
    run_units(units(), fn, RAW, tag="feedback")
    final = {r["qid"]: r for r in load(RAW)}
    json.dump(final, open(OUT, "w"), ensure_ascii=False, indent=1)
    for split in ("dev", "test"):
        L = [r for r in final.values() if r["split"] == split]
        print(
            split,
            "all messages pass:",
            sum(all(r["ok"].values()) for r in L),
            "/",
            len(L),
            {t: sum(r["ok"][t] for r in L) for t in SPEC},
        )
