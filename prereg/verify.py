"""Check that the cards, the data and the list of effects in this repository are those frozen before the test run.

Usage: python prereg/verify.py
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import rq2  # noqa: E402
from learnsim.cards import card, preamble  # noqa: E402


def text_hash(fields: dict, keys) -> str:
    """Hash of the parts of a card that the LLM reads or that the framework enforces."""
    return hashlib.sha256(json.dumps([fields.get(k) for k in keys]).encode()).hexdigest()


def main() -> bool:
    plan = json.loads((ROOT / "prereg/plan.json").read_text(encoding="utf-8"))
    checks = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h for f, h in plan["sha256"]["data"].items()}
    for name, h in plan["sha256"]["cards"].items():
        now = (
            text_hash(preamble(), ("operator", "executor", "duties", "first_person_header"))
            if name == "preamble"
            else text_hash(card(name), ("slot", "ops", "rule", "first_person"))
        )
        checks[f"card {name}"] = now == h
    for key, effects in (("effects", rq2.EFFECTS), ("exploratory", rq2.EXPLORATORY)):
        checks[key] = [tuple(e.values()) for e in plan[key]] == [(n, p, t, list(a)) for n, p, t, a in effects]
    for name, ok in checks.items():
        print(f"{'ok     ' if ok else 'CHANGED'}  {name}")
    print(f"{sum(checks.values())} of {len(checks)} unchanged since {plan['frozen_on']}")
    return all(checks.values())


if __name__ == "__main__":
    sys.exit(not main())
