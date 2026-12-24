"""Mechanism cards: theories of learning stated in words, one YAML file per card (see cards/README.md).

A card implements one sub-mechanism ("slot"). The LLM reads two of its fields: the third-person `rule`, which is what
the theory prescribes for every student, and the `first_person` text, in which the student describes how the rule plays
out for them. `ops` lists the memory operations the card may perform; the framework enforces it (see memory.py).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

CARD_DIR = Path(__file__).resolve().parents[1] / "cards"
SLOTS = ("encoding", "revision", "consolidation", "forgetting", "retrieval", "execution")
DEFAULT_CARDS = {
    "encoding": "G1",
    "revision": "W1",
    "consolidation": "C1",
    "forgetting": "F1",
    "retrieval": "R1",
    "execution": "X1",
}


@lru_cache(maxsize=None)
def card(card_id: str) -> dict:
    """The card with this id, e.g. card("F1")."""
    for f in CARD_DIR.glob(f"*/{card_id}.yaml"):
        if not f.parent.name.startswith("_"):
            return yaml.safe_load(f.read_text(encoding="utf-8"))
    raise KeyError(f"no card {card_id!r} in {CARD_DIR}")


@lru_cache(maxsize=1)
def preamble() -> dict:
    """Instructions shared by all cards: what an operator is, and what each sub-mechanism is responsible for."""
    return yaml.safe_load((CARD_DIR / "_shared/preamble.yaml").read_text(encoding="utf-8"))


def card_block(card_id: str, include_fp: bool = True, fp_override: str | None = None) -> str:
    """The card as the LLM reads it: the rule and, unless include_fp is False, the first-person text.
    fp_override replaces the card's default first-person text by a personal description of this student."""
    c = card(card_id)
    text = "MECHANISM CARD:\n" + c["rule"].strip()
    fp = fp_override or c.get("first_person")
    if include_fp and fp:
        text += (
            "\n\nIN THE STUDENT'S OWN WORDS:\n" + preamble()["first_person_header"].strip() + '\n"' + fp.strip() + '"'
        )
    return text
