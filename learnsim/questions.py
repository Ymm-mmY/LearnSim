"""The question bank: Eedi diagnostic questions whose distractors are labelled with misconceptions (see data/README.md)."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ITEMS_PATH = Path(__file__).resolve().parents[1] / "data/questions/items.json"
LETTERS = "ABCD"


@lru_cache(maxsize=1)
def bank() -> dict:
    return json.loads(ITEMS_PATH.read_text(encoding="utf-8"))


def item(qid) -> dict:
    return bank()["items"][str(qid)]


def misconception(mid) -> dict:
    return bank()["misconceptions"][str(mid)]


def options(qid: str):
    """The correct answer and the labelled distractors in a fixed pseudo-random order.
    Returns (letter -> text, correct letter, letter -> misconception id, None for the correct option)."""
    it = item(qid)
    opts = [(it["correct"], None)] + [(d["text"], d["mid"]) for d in it["distractors"]]
    opts.sort(key=lambda o: hashlib.sha256((qid + "|" + o[0]).encode()).hexdigest())
    text = {LETTERS[i]: o[0] for i, o in enumerate(opts)}
    mids = {LETTERS[i]: o[1] for i, o in enumerate(opts)}
    return text, next(L for L, m in mids.items() if m is None), mids


def render_question(qid: str) -> str:
    text, _, _ = options(qid)
    return item(qid)["stem"].strip() + "\n" + "\n".join(f"{L}) {t}" for L, t in text.items())
