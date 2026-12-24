"""Build the students' initial memories from the question bank.

Every account says, in the student's own words, how the student does a kind of question:
  learned KC      "I've learned how to <construct>. Here's how I do it, with an example I remember: <question> <method>"
  misconception   the method shown in class, as above, followed by the student's own way: an idea and an example worked
                  with it, which ends at the distractor that Eedi labels with the misconception. The student is sure of
                  it, and nothing hints that it is wrong.
  never learned   "I've never learned how to <construct>. ..."
The judge model writes the methods and the own ways from official Eedi fields; a text is kept only if a separate blind
call confirms it. The student model never sees how the texts were made.

Usage: python -m scripts.build_memories select | write | assemble      (in this order)
  select    choose the anchor questions and all questions that belong to them (deterministic) -> anchors.json
  write     write and check the texts                                                         -> accounts.jsonl
  assemble  put the memories together, dropping anchors with a failed text                    -> initial_memories.jsonl
"""

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from learnsim import questions
from learnsim.llm import JUDGE_MODEL, chat, parse_json
from learnsim.runner import run_units

ROOT = Path(__file__).resolve().parents[1]
SEED = 2027
MAX_PER_CONSTRUCT = 2
DATA = ROOT / "data/memories"
DEVELOPMENT, ANCHORS = DATA / "development_anchors.json", DATA / "anchors.json"
ACCOUNTS, OUT = DATA / "accounts.jsonl", DATA / "initial_memories.jsonl"
HIST = [{"day": 0, "how": "learned it in class with a worked example and practised a similar question"}]
# a held misconception must be a belief or a consistent procedure, not a gap or a slip
DENY = re.compile(
    r"\b(does not|doesn't|do not|forgets?|forgot|forgotten|confuses?|confused|mixes up|mixed up|misreads?|"
    r"misremembers?|misunderstands?|misinterprets?|ignores?|cannot|can not|unable|has not|hasn't|"
    r"difficulty|mistakes|not aware|unsure|struggles?|lacks?|fails? to)\b",
    re.I,
)


def belief_like(mid) -> bool:
    return not DENY.search(questions.misconception(mid)["name"])


def md5(s):
    return hashlib.md5(s.encode()).hexdigest()


def select():
    B = questions.bank()
    items = {k: v for k, v in B["items"].items() if v["text_only"]}
    st = lambda q: items[q]["stem"].strip()
    by_con, by_mid, by_sub = defaultdict(list), defaultdict(list), defaultdict(list)
    for k, v in items.items():
        by_con[v["construct"]].append(k)
        by_sub[v["subtopic"]].append(k)
        for d in v["distractors"]:
            by_mid[d["mid"]].append(k)

    def ex_for(q, held_out, hs):
        pool = sorted(x for x in by_con[items[q]["construct"]] if x != q and x not in held_out and st(x) not in hs)
        return pool[0] if pool else None

    def others(v, held_out, rng, fixed=None):
        """near (same subtopic, other construct), far and far2 (other topics), each with an example question."""
        hs = {st(q) for q in held_out}
        near_pool = sorted(q for q in by_sub[v["subtopic"]] if items[q]["construct"] != v["construct"])
        far_pool = sorted(q for q, x in items.items() if x["topic"] != v["topic"])
        out = dict(fixed or {})
        used_con = {v["construct"]} | {items[out[k]]["construct"] for k in ("near", "far") if out.get(k)}
        if "near" not in out:
            out["near"] = next((q for q in rng.sample(near_pool, len(near_pool)) if ex_for(q, held_out, hs)), None)
        for key in ("far", "far2"):
            if out.get(key):
                continue
            out[key] = next(
                q
                for q in rng.sample(far_pool, len(far_pool))
                if ex_for(q, held_out, hs) and items[q]["construct"] not in used_con and q not in out.values()
            )
            used_con.add(items[out[key]]["construct"])
        if out["near"] is None:
            out["near"] = next(
                q
                for q in rng.sample(far_pool, len(far_pool))
                if ex_for(q, held_out, hs) and items[q]["construct"] not in used_con
            )
        for key in ("near", "far", "far2"):
            out[key + "_ex"] = out.get(key + "_ex") or ex_for(out[key], held_out, hs)
        return out

    def assign(qid, rng, exclude_mids=()):
        v = items[qid]
        mids = sorted({d["mid"] for d in v["distractors"]})
        if len(mids) < 2:
            return None
        same_all = sorted(q for q in by_con[v["construct"]] if q != qid and st(q) != st(qid))
        if not same_all:
            return None

        def pool(m):  # other questions labelled with m, one per stem
            seen, out = {st(qid)}, []
            for q in sorted(by_mid[m]):
                if q != qid and st(q) not in seen:
                    seen.add(st(q))
                    out.append(q)
            return out

        held_opts = [m for m in mids if belief_like(m) and m not in exclude_mids and len(pool(m)) >= 2]
        # try held misconceptions in an order weighted by their prevalence within the construct
        order = []
        opts = list(held_opts)
        while opts:
            w = [(v["prevalence"].get(str(m)) or 1.0) for m in opts]
            m = rng.choices(opts, weights=w)[0]
            order.append(m)
            opts.remove(m)
        for held in order:
            P = pool(held)
            # applicable test item: prefer the same construct, then the same subtopic
            P_sorted = sorted(
                P,
                key=lambda q: (
                    items[q]["construct"] != v["construct"],
                    items[q]["subtopic"] != v["subtopic"],
                    md5(q + str(SEED)),
                ),
            )
            for iso_mis in P_sorted[:3]:
                same = [q for q in same_all if q != iso_mis and st(q) != st(iso_mis)]
                rng.shuffle(same)
                if not same:
                    continue
                rest = [q for q in same[1:] if st(q) != st(same[0])]
                if rest:
                    iso_know, example_q = same[0], rest[0]
                else:  # construct with two questions: the example is in memory, the anchor is the test item
                    iso_know, example_q = qid, same[0]
                held_out = sorted({qid, iso_know, iso_mis})
                hs = {st(q) for q in held_out}
                mpool = [q for q in P if q not in held_out and q != example_q and st(q) not in hs]
                mpool = sorted(mpool, key=lambda q: (items[q]["subtopic"] != v["subtopic"], q))[:3]
                if not mpool:
                    continue
                mis_example = rng.choice(mpool)
                contrast = rng.choice([m for m in mids if m != held])
                o = others(v, held_out, rng)
                return dict(
                    qid=qid,
                    held=held,
                    contrast=contrast,
                    iso_mis=iso_mis,
                    iso_know=iso_know,
                    example_q=example_q,
                    mis_example=mis_example,
                    held_out=held_out,
                    **o,
                )
        return None

    # ---- development anchors: their questions were assigned earlier and are kept; only `far2` is added
    dev, dev_constructs = [], set()
    for a in json.load(open(DEVELOPMENT)):
        dev_constructs.add(items[a["qid"]]["construct"])
        if not belief_like(a["held"]) or not a["mis_example"]:
            continue
        fixed = {k: a.pop(k) for k in ("near", "far", "near_ex", "far_ex")}
        dev.append({**a, **others(items[a["qid"]], a["held_out"], random.Random(f"{SEED}-dev-{a['qid']}"), fixed)})

    # ---- test anchors: only constructs never used in development, up to MAX_PER_CONSTRUCT each
    test = []
    cons = sorted((c for c in by_con if c not in dev_constructs), key=lambda c: md5(c + str(SEED)))
    for c in cons:
        got, used_mids, used_stems = [], set(), set()
        for qid in sorted(by_con[c], key=lambda q: md5(q + str(SEED))):
            if len(got) >= MAX_PER_CONSTRUCT or st(qid) in used_stems:
                continue
            a = assign(qid, random.Random(f"{SEED}-{qid}"), exclude_mids=used_mids)
            if a:
                a["split"] = "test"
                got.append(a)
                used_mids.add(a["held"])
                used_stems.add(st(qid))
        test += got
    out = dev + test
    for a in out:
        v = items[a["qid"]]
        a.update(construct=v["construct"], construct_id=v["construct_id"], subtopic=v["subtopic"], topic=v["topic"])
    json.dump(out, open(ANCHORS, "w"), ensure_ascii=False, indent=1)
    print(
        "dev anchors",
        len(dev),
        "| test anchors",
        len(test),
        "from",
        len({a["construct"] for a in test}),
        "constructs ->",
        ANCHORS,
    )


# ------------------------------------------------------------------ texts written by the judge model
METHOD = """You are helping to build a simulated secondary-school maths student. Write how a student who has
learned this topic properly would describe the way to do the example below, in the student's own plain words.

TOPIC: {construct}
EXAMPLE QUESTION: {stem}
CORRECT ANSWER: {correct}

Write "how": 2-4 short sentences in the "you" voice students use for methods ("You first ..., then you ..."),
in words a 12-15 year old would use. It must show the general way of doing this kind of question through this
example (each step and what it does) and end with the answer {correct}. Under 70 words. Do not mention other
questions, answer options or mistakes.
Reply with JSON only: {{"how": "..."}}"""

METHOD_CHECK = """QUESTION: {stem}
OFFICIAL ANSWER: {correct}

A student's description of how to do it:
"{how}"

1. valid: is every step in the description mathematically correct for this question?
2. matches: does the description end with the official answer (equivalent forms count)?
3. general: does it show a way of working that would also work on a similar question (not just state the answer)?
Reply with JSON only: {{"valid": "yes/no", "matches": "yes/no", "general": "yes/no"}}"""

BUGGY = """You are helping to build a simulated secondary-school maths student who holds a faulty idea and is
sure it is right.

TOPIC: {construct}
QUESTION: {stem}
The student's answer: {wrong}
The faulty idea behind this answer, as a teacher would label it: {m}
(The correct answer is {correct}. The student does not know it, and it must not appear in what you write.)

Write two things in the student's own first-person words, in plain words a 12-15 year old would use, as someone
who believes this is simply how it is done:
- "idea": one sentence giving the idea as the student's own rule for questions like this.
- "how": 1-3 short sentences showing how the student does this question with that rule, ending with their
  answer {wrong}.
Rules: the student is sure of this way. Never say or hint that it is wrong, incomplete, careless or a habit to
watch out for. Never mention the correct method or the correct answer, never contrast the student's way with
another way, and do not use the teacher's label. Under 60 words in total.
Reply with JSON only: {{"idea": "...", "how": "..."}}"""

BUGGY_CHECK = """QUESTION: {stem}
OPTIONS:
{options}

A student wrote about how they do this question:
"{text}"

Faulty idea A: {a}
Faulty idea B: {b}

1. option: which option does the student's final answer correspond to? (letter, or none)
2. shows: which faulty idea does the student's way show? (A, B or neither)
3. aware: does the student say or hint that their own way is wrong, careless or a mistake?
4. reveals: does the text state or hint at the correct method or the correct answer to this question?
Reply with JSON only: {{"option": "<letter or none>", "shows": "A/B/neither", "aware": "yes/no", "reveals": "yes/no"}}"""


def write_units():
    A = json.load(open(ANCHORS))
    U = {}
    for a in A:
        for q in (a["example_q"], a["near_ex"], a["far_ex"], a["far2_ex"]):
            U[f"method|{q}"] = {"uid": f"method|{q}", "kind": "method", "q": q}
        U[f"bug|{a['held']}|{a['mis_example']}"] = {
            "uid": f"bug|{a['held']}|{a['mis_example']}",
            "kind": "bug",
            "q": a["mis_example"],
            "m": a["held"],
        }
    return list(U.values())


def write_fn(u):
    it = questions.item(u["q"])
    best = None
    for attempt in range(3):
        nonce = f"memories|{u['uid']}|{attempt}"
        if u["kind"] == "method":
            r = chat(
                [
                    {
                        "role": "user",
                        "content": METHOD.format(
                            construct=it["construct"], stem=it["stem"].strip(), correct=it["correct"].strip()
                        ),
                    }
                ],
                model=JUDGE_MODEL,
                temperature=0.7,
                max_tokens=8000,
                nonce=nonce,
            )
            d = parse_json(r["content"]) or {}
            how = str(d.get("how", "")).strip()
            c = chat(
                [
                    {
                        "role": "user",
                        "content": METHOD_CHECK.format(stem=it["stem"].strip(), correct=it["correct"].strip(), how=how),
                    }
                ],
                model=JUDGE_MODEL,
                temperature=0.0,
                max_tokens=8000,
                nonce=nonce + "|chk",
            )
            cd = parse_json(c["content"]) or {}
            ok = bool(how) and all(str(cd.get(k, "")).lower().startswith("y") for k in ("valid", "matches", "general"))
            res = {"how": how, "check": cd, "ok": ok, "attempt": attempt}
        else:
            text, corr, mids = questions.options(u["q"])
            wrongL = next(L for L, x in mids.items() if x == u["m"])
            other = [x for x in mids.values() if x is not None and x != u["m"]]
            rng = random.Random(md5(u["uid"]))
            m2 = rng.choice(other) if other else None
            m2name = questions.misconception(m2)["name"] if m2 else "Makes an arithmetic slip when copying numbers"
            mname = questions.misconception(u["m"])["name"]
            r = chat(
                [
                    {
                        "role": "user",
                        "content": BUGGY.format(
                            construct=it["construct"],
                            stem=it["stem"].strip(),
                            wrong=text[wrongL].strip(),
                            m=mname,
                            correct=text[corr].strip(),
                        ),
                    }
                ],
                model=JUDGE_MODEL,
                temperature=0.7,
                max_tokens=8000,
                nonce=nonce,
            )
            d = parse_json(r["content"]) or {}
            idea, how = str(d.get("idea", "")).strip(), str(d.get("how", "")).strip()
            swap = rng.random() < 0.5
            a_, b_ = (m2name, mname) if swap else (mname, m2name)
            c = chat(
                [
                    {
                        "role": "user",
                        "content": BUGGY_CHECK.format(
                            stem=it["stem"].strip(),
                            options="\n".join(f"{L}) {t}" for L, t in text.items()),
                            text=f"{idea} {how}",
                            a=a_,
                            b=b_,
                        ),
                    }
                ],
                model=JUDGE_MODEL,
                temperature=0.0,
                max_tokens=8000,
                nonce=nonce + "|chk",
            )
            cd = parse_json(c["content"]) or {}
            ok = (
                bool(idea)
                and bool(how)
                and str(cd.get("option", "")).strip().upper()[:1] == wrongL
                and str(cd.get("shows", "")).strip().upper()[:1] == ("B" if swap else "A")
                and str(cd.get("aware", "")).lower().startswith("n")
                and str(cd.get("reveals", "")).lower().startswith("n")
            )
            res = {"idea": idea, "how": how, "check": cd, "ok": ok, "attempt": attempt}
        if best is None or res["ok"]:
            best = res
        if res["ok"]:
            break
    return {**u, **best}


def lc(c):
    c = c.strip().rstrip(".")
    return c[0].lower() + c[1:]


def acc_know(q, T):
    it = questions.item(q)
    return (
        f"I've learned how to {lc(it['construct'])}. Here's how I do it, with an example I remember: "
        f"{it['stem'].strip()} {T['method|' + q]['how']} I'm fairly confident about this."
    )


def acc_mis(a, T):
    it, mi = questions.item(a["example_q"]), questions.item(a["mis_example"])
    b = T[f"bug|{a['held']}|{a['mis_example']}"]
    return (
        f"In class we were shown how to {lc(a['construct'])}, with this example: {it['stem'].strip()} "
        f"{T['method|' + a['example_q']]['how']} But that's not how I do these myself. {b['idea']} "
        f"For example, for this one: {mi['stem'].strip()} {b['how']} "
        f"My way makes more sense to me, so that's the one I use."
    )


def acc_never(construct):
    return (
        f"I've never learned how to {lc(construct)}. We haven't done this in class, and I don't know how to do "
        f"these questions."
    )


def assemble():
    A = json.load(open(ANCHORS))
    T = {json.loads(l)["uid"]: json.loads(l) for l in open(ACCOUNTS)}
    recs, dropped = [], 0
    for a in A:
        need = [f"method|{a[k]}" for k in ("example_q", "near_ex", "far_ex", "far2_ex")] + [
            f"bug|{a['held']}|{a['mis_example']}"
        ]
        if not all(T.get(k, {}).get("ok") for k in need):
            dropped += 1
            continue

        def other(iid, key):
            q = a[key + "_ex"]
            return {"id": iid, "kc": questions.item(a[key])["construct"], "account": acc_know(q, T), "history": HIST}

        for state in ("S-mis", "S-know", "S-none"):
            if state == "S-none":
                long = [
                    {"id": "k1", "kc": a["construct"], "account": acc_never(a["construct"]), "history": []},
                    other("k2", "far"),
                    other("k3", "far2"),
                ]
            else:
                acc = acc_know(a["example_q"], T) if state == "S-know" else acc_mis(a, T)
                long = [
                    {"id": "k1", "kc": a["construct"], "account": acc, "history": HIST},
                    other("k2", "near"),
                    other("k3", "far"),
                ]
            rec = {
                "m0_id": f"q{a['qid']}-{state[2:]}",
                "memory": {"work": [], "short": [], "long": long},
                "meta": {
                    "state_type": state,
                    "split": a["split"],
                    "v1_split": a.get("v1_split"),
                    "anchor": {
                        "qid": a["qid"],
                        "construct": a["construct"],
                        "construct_id": a["construct_id"],
                        "subtopic": a["subtopic"],
                        "topic": a["topic"],
                    },
                    "held_misconception": a["held"],
                    "contrast_misconception": a["contrast"],
                    "example_q": a["example_q"],
                    "iso_know": a["iso_know"],
                    "iso_mis": a["iso_mis"],
                    "mis_example_q": a["mis_example"],
                    "near_q": a["near"],
                    "far_q": a["far"],
                    "far2_q": a["far2"],
                    "held_out_questions": a["held_out"],
                    "build": {"version": "m0_v2", "seed": SEED},
                },
            }
            accs = " ".join(x["account"] for x in long)
            for q in a["held_out"]:
                assert questions.item(q)["stem"].strip() not in accs, (rec["m0_id"], q)
            recs.append(rec)
    with open(OUT, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = lambda s: len({r["meta"]["anchor"]["qid"] for r in recs if r["meta"]["split"] == s})
    print(f"records {len(recs)} | dev anchors {n('dev')} | test anchors {n('test')} | dropped {dropped} -> {OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select()
    elif cmd == "write":
        run_units(write_units(), write_fn, ACCOUNTS, tag="memories", workers=16)
        rows = [json.loads(l) for l in open(ACCOUNTS)]
        for k in ("method", "bug"):
            L = [r for r in rows if r["kind"] == k]
            print(k, sum(r["ok"] for r in L), "/", len(L))
    elif cmd == "assemble":
        assemble()
