"""Shared by all experiments: data, events, asking a test question, statistics, command line.

An anchor is a question together with everything that belongs to it: its construct, used as the KC; the misconception M
that a student may hold; the test question for the KC (iso_know) and the one for M (iso_mis); and the initial memories of
a student who has learned the KC (S-know), holds M (S-mis) or has never learned the KC (S-none).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from learnsim import questions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs" / os.environ.get("LEARNSIM_RUNS", "main")  # results of one full run
BASELINES = ["B-prompt", "B-prompt-free", "B-mem", "B-cardprompt"]


# ------------------------------------------------------------------ data
@lru_cache(maxsize=None)
def _json(name):
    text = (DATA / name).read_text(encoding="utf-8")
    return [json.loads(x) for x in text.splitlines()] if name.endswith("l") else json.loads(text)


@lru_cache(maxsize=1)
def _memories() -> dict:
    return {(r["meta"]["anchor"]["qid"], r["meta"]["state_type"]): r for r in _json("memories/initial_memories.jsonl")}


def m0(qid, state) -> dict:
    """The initial memory of a student: state is "S-know", "S-mis" or "S-none"."""
    return copy.deepcopy(_memories()[(qid, state)]["memory"])


def meta(qid) -> dict:
    return _memories()[(qid, "S-mis")]["meta"]


def kc(qid) -> str:
    return meta(qid)["anchor"]["construct"]


def held(qid) -> int:
    """Id of the misconception M of an anchor."""
    return meta(qid)["held_misconception"]


def held_name(qid) -> str:
    return questions.misconception(held(qid))["name"]


def feedback(qid) -> dict:
    """The feedback messages of an anchor, by type."""
    return _json("feedback/feedback.json")[qid]["texts"]


@lru_cache(maxsize=1)
def _accounts() -> dict:
    return {r["uid"]: r for r in _json("memories/accounts.jsonl")}


def worked_solution(qid) -> str:
    """The method for the example question of an anchor's KC."""
    return _accounts()["method|" + meta(qid)["example_q"]]["how"]


def anchors(split, need=("stim",), limit=None) -> list[str]:
    """The anchors of a split that pass every check in `need` ("!" = checked and failed); `limit` draws a fixed sample.
    stim         all six feedback messages have the features their type requires
    know         the remembered method is enough to answer iso_know
    mis          the student's own way leads to the distractor labelled with M on iso_mis
    anchor       the same on the anchor question itself
    know_anchor  the remembered method is enough to answer the anchor question"""
    checks, messages = _json("memories/question_checks.json"), _json("feedback/feedback.json")

    def passes(q, n):
        if n == "stim":
            return q in messages and all(messages[q]["ok"].values())
        if n.startswith("!"):
            return checks.get(q, {}).get(n[1:]) is False
        return checks.get(q, {}).get(n, False)

    qs = sorted(q for (q, state), r in _memories().items() if state == "S-mis" and r["meta"]["split"] == split)
    qs = [q for q in qs if all(passes(q, n) for n in need)]
    return sorted(random.Random(7).sample(qs, min(limit, len(qs)))) if limit else qs


def unlearned(qid) -> dict:
    """Memory of a student who says it has never learned the anchor's KC, and who knows two KCs from other topics."""
    return m0(qid, "S-none")


def blank(qid) -> dict:
    """As `unlearned`, but with no item at all for the anchor's KC: the student has not met it yet."""
    m = unlearned(qid)
    m["long"] = [it for it in m["long"] if it["kc"] != kc(qid)]
    return m


# ------------------------------------------------------------------ events
def wrong_answer(qid):
    """(letter, text) of the distractor that M leads to on the anchor question."""
    text, _, mids = questions.options(qid)
    letter = next(L for L, x in mids.items() if x == held(qid))
    return letter, text[letter]


def fb_event(qid, ftype, t=0, message=None) -> dict:
    """Feedback on the anchor question. The event shows the question and the student's answer but not the options, so
    that nothing in it gives the correct answer away. `message` replaces the stored text."""
    return {
        "time": t,
        "type": "feedback",
        "source": "tutor",
        "kc": kc(qid),
        "content": f"Question: {questions.item(qid)['stem'].strip()}\nThe student answered: "
        f"{wrong_answer(qid)[1].strip()}\nTutor: {message or feedback(qid)[ftype]}",
    }


def lesson_event(qid, how, t=0) -> dict:
    """A lesson on the example question of the anchor's KC, either "told" or "generated" by the student."""
    lead = {
        "told": "The tutor showed the student how to do it",
        "generated": "With only a small hint from the tutor, the student worked it out themselves",
    }[how]
    return {
        "time": t,
        "type": "instruction",
        "source": "tutor",
        "kc": kc(qid),
        "content": f"Question: {questions.item(meta(qid)['example_q'])['stem'].strip()}\n{lead}: {worked_solution(qid)}",
    }


# ------------------------------------------------------------------ test questions
def needs_options(qid) -> bool:
    return _json("questions/needs_options.json").get(qid, False)


def ask(student, qid, day=None) -> dict:
    """Ask one test question. The student answers from the stem alone and the answer is mapped to an option afterwards;
    a question that cannot be answered without its options is shown with them. An answer that matches no option, such as
    "I don't know", is scored as a uniformly random guess."""
    text, correct, mids = questions.options(qid)
    stem = None if needs_options(qid) else questions.item(qid)["stem"]
    r = student.answer(questions.render_question(qid), day=day, stem=stem, n_options=len(text))
    a, guessed = r.get("answer"), bool(r.get("guessed"))
    if a not in text:
        h = int(hashlib.sha256(f"{student.sid}|{qid}|guess".encode()).hexdigest(), 16)
        a, guessed = sorted(text)[h % len(text)], True
    return {
        "test_q": qid,
        "answer": a,
        "correct": a == correct,
        "chose_mid": mids.get(a),
        "work": r.get("work"),
        "result": r.get("result"),
        "guessed": guessed,
        "recalled": r.get("recalled"),
        "chance": 1 / len(text),
        "shown_options": stem is None,
    }


def outcomes(row) -> dict:
    """The outcomes of a test answer. recall: correct and not a random guess; mis: the distractor labelled with M."""
    t = row["test"]
    correct, dk = bool(t["correct"]), bool(t.get("guessed"))
    return {
        "qid": row["qid"],
        "correct": int(correct),
        "recall": int(correct and not dk),
        "dk": int(dk),
        "mis": int(t.get("chose_mid") == held(row["qid"])),
        "above": int(correct) - t["chance"],
    }


# ------------------------------------------------------------------ statistics
def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def per_anchor(rows, key) -> dict:
    """qid -> mean of rows[key], ignoring missing values."""
    d = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            d[r["qid"]].append(float(r[key]))
    return {q: mean(v) for q, v in d.items()}


def _clusters(values: dict) -> list[tuple[float, int]]:
    """(sum, count) of the values of every construct: its anchors are related and are resampled together."""
    g = defaultdict(list)
    for q in sorted(values):
        g[kc(q)].append(values[q])
    return [(sum(g[c]), len(g[c])) for c in sorted(g)]


def bootstrap(values: dict, minus: dict | None = None, B=2000, seed=0) -> list[float]:
    """Sorted bootstrap distribution of the mean over anchors, or of the difference of two means (`minus` holds other
    anchors, resampled on their own)."""
    a, b, rng = _clusters(values), _clusters(minus) if minus else None, random.Random(seed)

    def resample(clusters):
        drawn = [rng.choice(clusters) for _ in clusters]
        return sum(s for s, _ in drawn) / sum(n for _, n in drawn)

    return sorted(resample(a) - (resample(b) if b else 0) for _ in range(B))


def interval(estimate, dist, n) -> list:
    """[estimate, lower and upper end of the 95% interval, number of anchors]"""
    B = len(dist)
    return [round(estimate, 4), round(dist[int(0.025 * B)], 4), round(dist[int(0.975 * B)], 4), n]


def boot(values: dict):
    """Mean over anchors (qid -> value) with a 95% cluster-bootstrap interval over constructs."""
    return interval(mean(values.values()), bootstrap(values), len(values)) if values else None


def level(rows, key):
    return boot(per_anchor(rows, key))


def diff(rows_a, rows_b, key):
    """Difference between two conditions, paired by anchor."""
    a, b = per_anchor(rows_a, key), per_anchor(rows_b, key)
    return boot({q: a[q] - b[q] for q in a if q in b})


def udiff(rows_a, rows_b, key):
    """Difference between two conditions that use different anchors."""
    a, b = per_anchor(rows_a, key), per_anchor(rows_b, key)
    if not a or not b:
        return None
    return interval(mean(a.values()) - mean(b.values()), bootstrap(a, b), len(a) + len(b))


def significant(v) -> bool:
    return bool(v) and (v[1] > 0 or v[2] < 0)


# ------------------------------------------------------------------ files and command line
def save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def read(path):
    """A JSON file, or None if it does not exist."""
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def fmt(v, signed=False) -> str:
    """0.40 [0.29, 0.51]"""
    return (
        "-"
        if not v
        else f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
        if signed
        else f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    )


def parser(doc, *commands, split="test") -> argparse.ArgumentParser:
    """The options that all experiments share. Several commands may be given; they run in the order listed here."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("commands", nargs="+", choices=commands, metavar="command", help=" | ".join(commands))
    p.add_argument("--split", default=split, choices=["dev", "test"])
    p.add_argument("--limit", type=int, help="use only this many anchors (a fixed random sample)")
    p.add_argument("--workers", type=int, default=16, help="parallel students")
    return p
