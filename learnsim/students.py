"""LearnSim students: a memory state plus one mechanism card per sub-mechanism.

All students, including the baselines (baselines.py), share one interface:
  learn(event)        experience an event {"time": day, "type", "source", "kc", "content"}
  advance(day)        let time pass until `day`
  end_session()       end the current session
  answer(task)        answer a test question -> {"answer": letter, "work", "result", "guessed", ...}
  reply(task)         reply in a dialogue    -> {"reply": str, ...}
"""

from __future__ import annotations

from .baselines import BASELINES
from .cards import DEFAULT_CARDS
from .llm import STUDENT_MODEL
from .memory import Memory
from .operators import execution_operator, memory_operator, retrieval_operator


class LearnSimStudent:
    kind = "LearnSim"

    def __init__(
        self,
        memory: dict,
        sid: str,
        cards: dict | None = None,
        include_fp: bool = True,
        model: str = STUDENT_MODEL,
        personal: dict | None = None,
    ):
        """memory:   initial memory {"work": [], "short": [], "long": [items]}
        sid:      identifier of this student; students with different ids get independent samples from the LLM
        cards:    slot -> card id, replacing the default card of that slot
        personal: slot -> this student's own first-person description, replacing the default text of the card"""
        self.mem = Memory(memory)
        self.cards = {**DEFAULT_CARDS, **(cards or {})}
        self.personal = dict(personal or {})
        self.sid, self.include_fp, self.model = sid, include_fp, model
        self.step = 0
        self.trace: list[dict] = []  # result of every operator call, in order

    # ---------------------------------------------------------------- learning
    def advance(self, day: int):
        """Forgetting acts on every item whenever time passes."""
        if day <= self.mem.day:
            return
        event = {
            "time": day,
            "type": "time_passes",
            "source": "clock",
            "content": f"Time passes from day {self.mem.day} to day {day} ({day - self.mem.day} days).",
        }
        self.mem.day = day
        if self.mem.items():
            self._change("forgetting", event, self.mem.items())

    def learn(self, event: dict):
        """Revision judges what is already in memory before encoding adds what is new."""
        self.advance(event.get("time", self.mem.day))
        kc = event.get("kc")
        related = lambda: self.mem.by_kc(kc) if kc else self.mem.items()
        if related():
            self._change("revision", event, related())
        self._change("encoding", event, related())

    def end_session(self):
        """Consolidation selects what lasts: short-term items that it does not move are lost."""
        if not self.mem.stores["short"]:
            return
        event = {"time": self.mem.day, "type": "session_end", "source": "clock", "content": "The session ends."}
        self._change("consolidation", event, self.mem.stores["short"])
        for it in self.mem.stores["short"]:
            self.mem.audit.append(
                {
                    "day": self.mem.day,
                    "card": self.cards["consolidation"],
                    "slot": "consolidation",
                    "op": {"op": "drop", "item": it["id"]},
                    "accepted": True,
                    "before": it["account"],
                }
            )
        self.mem.stores["short"] = []

    # ---------------------------------------------------------------- performing
    def answer(self, task: str, day: int | None = None, stem: str | None = None, n_options: int = 4) -> dict:
        """Answer a question with options. If `stem` is given, the student does not see the options and its free
        answer is mapped to one afterwards."""
        if day is not None:
            self.advance(day)
        recalled = self._retrieve(stem or task)
        r = self._execute(self.cards["execution"], task, stem=stem, n_options=n_options)
        return {
            "answer": r.get("answer"),
            "work": r.get("work"),
            "result": r.get("result"),
            "guessed": r.get("guessed"),
            "recalled": recalled,
        }

    def reply(self, task: str, context: str = "", style: str = "") -> dict:
        recalled = self._retrieve(task)
        card_id = {"X1": "X1-dialog"}.get(self.cards["execution"], self.cards["execution"])
        r = self._execute(card_id, task, mode="dialog", context=context, style=style)
        return {"reply": r.get("reply"), "work": r.get("work"), "recalled": recalled}

    def accounts(self) -> dict:
        """KC -> the student's current account of it."""
        return {it["kc"]: it["account"] for it in self.mem.items()}

    # ---------------------------------------------------------------- operator calls
    def _args(self, slot):
        self.step += 1
        return dict(
            nonce=f"{self.sid}|{self.step}|{slot[:3]}",
            include_fp=self.include_fp,
            model=self.model,
            fp_override=self.personal.get(slot),
        )

    def _change(self, slot, event, items):
        self.trace.append(memory_operator(self.mem, slot, self.cards[slot], event, items, **self._args(slot)))

    def _retrieve(self, task):
        self.trace.append(retrieval_operator(self.mem, self.cards["retrieval"], task, **self._args("retrieval")))
        return self.trace[-1]["recalled"]

    def _execute(self, card_id, task, **kw):
        self.trace.append(execution_operator(self.mem, card_id, task, **self._args("execution"), **kw))
        return self.trace[-1]


def make_student(
    kind: str,
    memory: dict,
    sid: str,
    cards: dict | None = None,
    model: str = STUDENT_MODEL,
    personal: dict | None = None,
):
    """A student of the given kind: "LearnSim" or one of the baselines."""
    if kind == "LearnSim":
        return LearnSimStudent(memory, sid, cards, model=model, personal=personal)
    return BASELINES[kind](memory, sid, cards=cards, model=model)
