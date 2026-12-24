"""Build the question bank from the public Eedi data (deterministic, no LLM).

Reads the two raw datasets described in data/README.md and writes data/questions/items.json: questions (stem, correct
answer, distractors with their misconception labels, construct, subject hierarchy) and misconceptions (name, questions).

Usage: python -m scripts.build_items
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/questions/items.json"
IMG = re.compile(r"!\[|image|diagram|shown|picture|graph|grid|table|chart|below|above|figure|\[img|png", re.I)


def part(t, k):
    m = re.search(r"### " + k + r":\s*(.*?)(?=\n### |\Z)", t, re.S)
    return m.group(1).strip() if m else None


def main():
    q = pd.read_parquet(RAW / "eedi_ir/queries_w_rels.parquet")
    q["qidx"] = q.qid.str.split("_").str[0]
    q["opt"] = q.qid.str.split("_").str[1]
    q["header"] = q["query"].map(lambda t: part(t, "Question"))
    q["correct"] = q["query"].map(lambda t: part(t, "Correct"))
    q["incorrect"] = q["query"].map(lambda t: part(t, "Incorrect"))
    h = q.header.str.split(r" \| ", n=2, expand=True)
    q["subject"], q["construct"], q["stem"] = h[0], h[1], h[2]
    g = pd.read_csv(RAW / "eedi_graph/construct-map.csv")
    gm = pd.read_csv(RAW / "eedi_graph/misconception-map.csv")
    cons = {r.ConstructName: r for r in g.itertuples()}
    prev = {
        (r.MisconceptionId, r.ConstructName): float(r.PercentageMisconceptionExistsInThisConstruct)
        for r in gm.itertuples()
    }
    items, miscon = {}, {}
    for qidx, d in q.groupby("qidx"):
        r0 = d.iloc[0]
        c = cons.get(r0.construct)
        dis = []
        seen = set()
        for r in d.itertuples():
            if r.incorrect in seen or r.incorrect == r0.correct:
                continue
            seen.add(r.incorrect)
            dis.append({"text": r.incorrect, "orig_option": r.opt, "mid": int(r.mid)})
            miscon.setdefault(int(r.mid), {"mid": int(r.mid), "name": r.misconception_name.strip(), "questions": []})
            miscon[int(r.mid)]["questions"].append(qidx)
        items[qidx] = {
            "qid": qidx,
            "subject": r0.subject,
            "construct": r0.construct,
            "construct_id": int(c.ConstructId) if c is not None else None,
            "subtopic": c.SubTopicName if c is not None else r0.subject,
            "topic": c.TopicName if c is not None else None,
            "stem": r0.stem,
            "correct": r0.correct,
            "distractors": dis,
            "text_only": not bool(IMG.search(r0.stem or "")),
            "prevalence": {str(x["mid"]): prev.get((x["mid"], r0.construct)) for x in dis},
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "source": "Eedi Mining Misconceptions (Kaggle 2024, via HF mirror cdtmc/eedi-ir; CC BY-NC 4.0) + "
            "Eedi Misconceptions Graph v1.0 (CC BY 4.0)",
            "items": items,
            "misconceptions": {str(k): v for k, v in miscon.items()},
        },
        open(OUT, "w"),
        ensure_ascii=False,
        indent=0,
    )
    print("items", len(items), "misconceptions", len(miscon), "->", OUT)


if __name__ == "__main__":
    main()
