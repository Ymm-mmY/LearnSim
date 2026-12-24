"""Forgetting in real students, as a coarse reference (Appendix "Further Analyses").

For every original problem that a student answers in ASSISTments 2012-13: correctness at the first attempt by the time
since the student's previous problem on the same skill, minus the mean correctness of that student on that skill.

Usage: python scripts/assistments_forgetting.py data/raw/2012-2013-data-with-predictions-4-final.csv
"""

import sys

import pandas as pd

COLUMNS = ["user_id", "skill_id", "start_time", "correct", "original"]
BINS = [
    ("same session (< 1 h)", 0, 1 / 24),
    ("same day", 1 / 24, 1),
    ("1-3 days", 1, 3),
    ("3-14 days", 3, 14),
    ("14-40 days", 14, 40),
    ("40-120 days", 40, 120),
]


def main(path):
    parts = []
    for d in pd.read_csv(path, usecols=COLUMNS, chunksize=2_000_000, low_memory=False):
        parts.append(d[(d["original"] == 1) & d["skill_id"].notna() & d["correct"].isin([0, 1])])
    d = pd.concat(parts)
    d["time"] = pd.to_datetime(d["start_time"], errors="coerce")
    d = d.dropna(subset=["time"]).sort_values(["user_id", "skill_id", "time"])
    pair = d.groupby(["user_id", "skill_id"])
    d["lag"] = (d["time"] - pair["time"].shift(1)).dt.total_seconds() / 86400
    d = d.dropna(subset=["lag"])
    d["residual"] = d["correct"] - d.groupby(["user_id", "skill_id"])["correct"].transform("mean")
    print(f"{len(d):,} responses, {d['user_id'].nunique():,} students, {d['skill_id'].nunique()} skills")
    for name, low, high in BINS:
        s = d[(d["lag"] >= low) & (d["lag"] < high)]
        print(
            f"{name:22s} n = {len(s):9,}   median lag {s['lag'].median():6.2f} days   correctness {s['correct'].mean():.3f}   "
            f"minus own mean {s['residual'].mean():+.3f}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
