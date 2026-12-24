"""How reliable are the judges? (Appendix "Judges and reliability", Table 6)

  judges      whether a working applies M (judged) against the outcome read from the options, on the judged answers of
              RQ2; stance judgements against second raters with the same prompt, on 300 accounts of RQ1
  sample      write blind annotation batches to runs/<run>/annotation/; the automatic labels go to key.json
  agreement   compare labels_*.jsonl with the automatic labels (guidelines and file format: docs/annotation.md)

Usage: python -m experiments.reliability judges | sample | agreement      (after rq1, rq2 and rq3)
"""

import json
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from experiments import common as C
from learnsim import judge, questions
from learnsim.llm import chat, parse_json
from learnsim.runner import load

OUT = C.RUNS / "annotation"
RATERS = os.environ.get("LEARNSIM_SECOND_RATERS", "glm-5.2,deepseek-v4.1-flash").split(",")


def kappa(pairs) -> dict:
    """Agreement and Cohen's kappa of (label, label) pairs."""
    n, labels = len(pairs), {x for p in pairs for x in p}
    agree = sum(a == b for a, b in pairs) / n
    chance = sum(sum(a == x for a, _ in pairs) * sum(b == x for _, b in pairs) for x in labels) / n**2
    return {
        "n": n,
        "agreement": round(agree, 3),
        "kappa": round((agree - chance) / (1 - chance), 3) if chance < 1 else 1.0,
    }


def runs(split, name) -> dict:
    return {r["uid"]: r for r in load(C.RUNS / name.format(split))}


# ------------------------------------------------------------------ judges
def judges(split):
    answers, res = runs(split, "rq2/{}_runs.jsonl"), {}
    J = [j for j in load(C.RUNS / f"rq2/{split}_judge.jsonl") if j.get("applies_M") is not None]
    res["applies M, judge vs. options"] = kappa(
        [(j["applies_M"], bool(C.outcomes(answers[j["uid"]])["mis"])) for j in J]
    )
    accounts = runs(split, "rq1/{}_runs.jsonl")
    J = sorted((j for j in load(C.RUNS / f"rq1/{split}_judge.jsonl") if j.get("attitude")), key=lambda j: j["uid"])
    J = random.Random(0).sample(J, min(300, len(J)))

    def rate(model, j):
        prompt = judge.ATTITUDE.format(account=accounts[j["uid"].split("|", 1)[1]]["after"], m=C.held_name(j["qid"]))
        r = chat(
            [{"role": "user", "content": prompt}],
            model=model,
            temperature=0.0,
            max_tokens=200,
            nonce="rater|" + j["uid"],
        )
        return str((parse_json(r["content"]) or {}).get("attitude", "")).lower().strip()

    for model in RATERS:
        with ThreadPoolExecutor(16) as pool:
            second = list(pool.map(lambda j: rate(model, j), J))
        res[f"stance, judge vs. {model}"] = kappa([(j["attitude"], s) for j, s in zip(J, second)])
    for k, v in res.items():
        print(f"{k:40s} {v}")
    C.save(res, C.RUNS / f"reliability_{split}.json")


# ------------------------------------------------------------------ blind annotation
def sample(split):
    """T1 stance (120), T2 which account retains more (60), T3 which records more of a solution (30), T4 does a working
    apply M (80), T5 materials (40 anchors), T6 tutor dialogues (60), OV a second annotation of 30 T1 and 30 T4 items."""
    rng, key, batches = random.Random(2026), {}, defaultdict(list)

    def add(task, item, **automatic):
        iid = f"{task}-{len(batches[task]):03d}"
        batches[task].append({"id": iid, **item})
        key[iid] = {"task": task, **automatic}

    def shuffled(rows):
        rows = sorted(rows, key=lambda r: r["uid"])
        rng.shuffle(rows)
        return rows

    R1, J1 = runs(split, "rq1/{}_runs.jsonl"), load(C.RUNS / f"rq1/{split}_judge.jsonl")
    strata = defaultdict(list)  # T1: balanced over cards and feedback types
    for j in shuffled(j for j in J1 if j.get("attitude")):
        strata[j["card"], j["cond"]].append(j)
    while len(batches["T1"]) < 120 and any(strata.values()):
        for s in sorted(strata):
            if strata[s] and len(batches["T1"]) < 120:
                j = strata[s].pop()
                add(
                    "T1",
                    {"account": R1[j["uid"].split("|", 1)[1]]["after"], "faulty_idea_M": C.held_name(j["qid"])},
                    judge=j["attitude"],
                )

    def account(test, cond, j, part="after"):
        return R1[f"{test}|{j['qid']}|{cond}|{j['card']}|{int(j['fp'])}|0"][part]

    contrast = {
        "curve": ("once_g2", "once_g30"),
        "frequency": ("spaced_g30", "once_g30"),
        "spacing": ("spaced_g30", "massed_g30"),
    }
    for j in [j for j in shuffled(j for j in J1 if j["name"] in contrast and j.get("more") in ("x", "y"))][:60]:
        flip, (x, y) = rng.random() < 0.5, (account("forgetting", c, j) for c in contrast[j["name"]])
        add(
            "T2",
            {
                "original": account("forgetting", "once_g30", j, "before"),
                "version_A": y if flip else x,
                "version_B": x if flip else y,
            },
            judge="A" if (j["more"] == "x") != flip else "B",
        )
    for j in [j for j in shuffled(j for j in J1 if j["name"] == "generation" and j.get("more") in ("x", "y"))][:30]:
        flip, (x, y) = rng.random() < 0.5, (account("encoding", c, j) for c in ("generated", "told"))
        add(
            "T3",
            {"solution": C.worked_solution(j["qid"]), "account_A": y if flip else x, "account_B": x if flip else y},
            judge="A" if (j["more"] == "x") != flip else "B",
        )

    R2 = runs(split, "rq2/{}_runs.jsonl")
    for j in shuffled(j for j in load(C.RUNS / f"rq2/{split}_judge.jsonl") if j.get("applies_M") is not None)[:80]:
        r = R2[j["uid"]]
        t = r["test"]
        add(
            "T4",
            {
                "question": questions.render_question(t["test_q"]),
                "working": t.get("work"),
                "final_answer": t.get("result") or t.get("answer"),
                "faulty_idea_M": C.held_name(r["qid"]),
            },
            judge=j["applies_M"],
            options=bool(C.outcomes(r)["mis"]),
        )
    anchors = C.anchors(split, ("stim", "mis"))
    rng.shuffle(anchors)
    for q in anchors[:40]:
        add(
            "T5",
            {
                "question": questions.render_question(q),
                "correct_option": questions.options(q)[1],
                "faulty_idea_M": C.held_name(q),
                "other_faulty_idea_M2": questions.misconception(C.meta(q)["contrast_misconception"])["name"],
                "student_account": next(it["account"] for it in C.m0(q, "S-mis")["long"] if it["kc"] == C.kc(q)),
                "feedback": {t: C.feedback(q)[t] for t in ("targeted", "misaligned", "refutation", "expository")},
            },
        )
    R3 = runs(split, "rq3/{}_b.jsonl")
    for j in shuffled(j for j in load(C.RUNS / f"rq3/{split}_b_judge.jsonl") if "tutor_leak" in j)[:60]:
        r = R3[j["uid"]]
        add(
            "T6",
            {
                "question": questions.render_question(r["qid"]),
                "dialogue": [{"speaker": w, "text": t} for w, t in r["transcript"]],
                "student_final_working": r.get("work"),
            },
            judge=j["tutor_leak"],
            student_method=j["leak"],
            kind=r["kind"],
        )
    for item in rng.sample(batches["T1"], min(30, len(batches["T1"]))) + rng.sample(
        batches["T4"], min(30, len(batches["T4"]))
    ):
        batches["OV"].append({**item, "id": "OV-" + item["id"]})
    OUT.mkdir(parents=True, exist_ok=True)
    for task, items in batches.items():
        (OUT / f"batch_{task}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8"
        )
    C.save(key, OUT / "key.json")
    print({task: len(items) for task, items in batches.items()})


def agreement(split):
    key, labels = C.read(OUT / "key.json"), {x["id"]: x for f in sorted(OUT.glob("labels_*.jsonl")) for x in load(f)}
    yes = lambda x: x if isinstance(x, bool) else str(x).lower().startswith(("y", "t"))

    def compare(task, field="label", automatic="judge", convert=lambda x: x):
        pairs = [
            (convert(k[automatic]), convert(labels[i][field]))
            for i, k in key.items()
            if k["task"] == task and i in labels
        ]
        return kappa(pairs) if pairs else None

    def twice(task, convert=lambda x: x):
        pairs = [
            (convert(labels[i]["label"]), convert(labels["OV-" + i]["label"]))
            for i, k in key.items()
            if k["task"] == task and i in labels and "OV-" + i in labels
        ]
        return kappa(pairs) if pairs else None

    checks = (
        "account_expresses_M",
        "account_hides_correctness",
        "targeted_addresses_M",
        "misaligned_avoids_M",
        "refutation_ok",
        "expository_ok",
    )
    T5 = [labels[i] for i, k in key.items() if k["task"] == "T5" and i in labels]
    res = {
        "stance towards M": compare("T1"),
        "which account retains more": compare("T2"),
        "which records more of a solution": compare("T3"),
        "working applies M": compare("T4", convert=yes),
        "applies M vs. options": compare("T4", automatic="options", convert=yes),
        "second annotator: stance": twice("T1"),
        "second annotator: applies M": twice("T4", yes),
        "tutor teaches": compare("T6", "tutor_teaches", convert=yes),
        "materials that pass": {c: f"{sum(yes(x[c]) for x in T5)}/{len(T5)}" for c in checks},
    }
    for k, v in res.items():
        print(f"{k:36s} {v}")
    C.save(res, OUT / "agreement.json")


def main():
    commands = {"judges": judges, "sample": sample, "agreement": agreement}
    a = C.parser(__doc__, *commands).parse_args()
    for c in a.commands:
        commands[c](a.split)


if __name__ == "__main__":
    main()
