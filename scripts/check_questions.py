"""Two blind checks of the test questions (judge model). Neither sees any student output.

  options   Can the question be answered from its stem alone? Questions that cannot ("Which of the following ...") are
            shown with their options to every student.                          -> data/questions/needs_options.json
  coverage  Does the way of working in an account lead to the expected answer? -> data/memories/question_checks.json
              know         the remembered method, applied to the test question `iso_know`, gives the correct answer
              mis          the student's own way, applied to `iso_mis`, gives the distractor labelled with M
              anchor       the same for the anchor question itself
              know_anchor  the remembered method, applied to the anchor, gives the correct answer
            Every experiment uses only the anchors that pass the checks it relies on (experiments/common.py).

Usage: python -m scripts.check_questions options | coverage
"""

import json
import sys
from pathlib import Path

from learnsim import questions
from learnsim.llm import JUDGE_MODEL, chat, parse_json
from learnsim.runner import load, run_units

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "runs/data"
ANCHORS = ROOT / "data/memories/anchors.json"
ACCOUNTS = ROOT / "data/memories/accounts.jsonl"

STEM_ONLY = """Below is the stem of a multiple-choice maths question, shown WITHOUT its answer options.

STEM:
{stem}

Can a student give a complete answer from the stem alone, so that the answer could afterwards be matched to one
of the options? Answer "no" if the stem refers to the options or cannot be answered without them (for example
"Which of the following ...", "Which calculation ...", "Which is the odd one out?", "Which step ...").
Reply with JSON only: {{"self_contained": "yes/no"}}"""

COVERAGE = """A student describes below how they do a certain kind of maths question.

STUDENT'S DESCRIPTION:
"{text}"

NEW QUESTION:
{question}

Suppose the student does the new question using only the way of working in their description, adapted in the
obvious way to the new question, and nothing else (no other method, rule or fact).
1. possible: can the new question be done with that way of working alone?
2. option: which option would the student end up with? (letter, or none if the description does not lead to one)
Reply with JSON only: {{"possible": "yes/no", "option": "<letter or none>"}}"""


def yes(x) -> bool:
    return str(x or "").lower().startswith("y")


# ------------------------------------------------------------------ options
def option_units():
    keys = ("qid", "iso_know", "iso_mis", "far", "near")
    return [{"uid": q} for q in sorted({a[k] for a in json.load(open(ANCHORS)) for k in keys})]


def check_options(u):
    r = chat(
        [{"role": "user", "content": STEM_ONLY.format(stem=questions.item(u["uid"])["stem"].strip())}],
        model=JUDGE_MODEL,
        temperature=0.0,
        max_tokens=4000,
        nonce="options|" + u["uid"],
    )
    return {"needs_options": not yes((parse_json(r["content"]) or {}).get("self_contained"))}


# ------------------------------------------------------------------ coverage
def coverage_units():
    texts, U = {r["uid"]: r for r in load(ACCOUNTS)}, []
    for a in json.load(open(ANCHORS)):
        method, own = texts.get("method|" + a["example_q"]), texts.get(f"bug|{a['held']}|{a['mis_example']}")
        if not (method and own and method["ok"] and own["ok"]):
            continue
        know = f"{questions.item(a['example_q'])['stem'].strip()} {method['how']}"
        mis = (
            f"{own['idea']} For example, for this one: {questions.item(a['mis_example'])['stem'].strip()} {own['how']}"
        )
        checks = [
            ("know", know, a["iso_know"], None),
            ("mis", mis, a["iso_mis"], a["held"]),
            ("anchor", mis, a["qid"], a["held"]),
        ]
        if a["iso_know"] != a["qid"]:  # otherwise `know` already is about the anchor
            checks.append(("know_anchor", know, a["qid"], None))
        U += [
            {"uid": f"{what}|{a['qid']}", "qid": a["qid"], "what": what, "text": text, "q": q, "m": m}
            for what, text, q, m in checks
        ]
    return U


def check_coverage(u):
    _, correct, mids = questions.options(u["q"])
    r = chat(
        [{"role": "user", "content": COVERAGE.format(text=u["text"], question=questions.render_question(u["q"]))}],
        model=JUDGE_MODEL,
        temperature=0.0,
        max_tokens=8000,
        nonce="coverage|" + u["uid"],
    )
    d = parse_json(r["content"]) or {}
    option = str(d.get("option", "")).strip().upper()[:1]
    if u["m"] is None:
        ok = option == correct and yes(d.get("possible"))
    else:
        ok = mids.get(option) == u["m"]
    return {"qid": u["qid"], "what": u["what"], "option": option, "possible": d.get("possible"), "ok": ok}


if __name__ == "__main__":
    if sys.argv[1] == "options":
        run_units(option_units(), check_options, RAW / "needs_options.jsonl", tag="options")
        rows = load(RAW / "needs_options.jsonl")
        json.dump({r["uid"]: r["needs_options"] for r in rows}, open(ROOT / "data/questions/needs_options.json", "w"))
        print("questions", len(rows), "| need their options", sum(r["needs_options"] for r in rows))
    elif sys.argv[1] == "coverage":
        run_units(coverage_units(), check_coverage, RAW / "question_checks.jsonl", tag="coverage")
        checks = {}
        for r in load(RAW / "question_checks.jsonl"):
            checks.setdefault(r["qid"], {})[r["what"]] = r["ok"]
        for c in checks.values():
            c.setdefault("know_anchor", c.get("know", False))
        json.dump(checks, open(ROOT / "data/memories/question_checks.json", "w"))
        print(
            "anchors",
            len(checks),
            {k: sum(c.get(k, False) for c in checks.values()) for k in ("know", "mis", "anchor", "know_anchor")},
        )
