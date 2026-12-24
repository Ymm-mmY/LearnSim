"""Baselines and controls. All start from the same accounts as LearnSim and share its interface (students.py).

  B-prompt        role-plays the student with all events in its prompt
  B-prompt-free   the same, but answers without seeing the options, as LearnSim does
  B-mem           a memory without cards: the LLM rewrites the student's notes after every event as it sees fit
  B-cardprompt    cards without a memory: all card texts are part of the role-play prompt
Controls (Appendix, "Answer options and external memory"):
  B-mem-free, B-cardprompt-free   answer without seeing the options
  LS-nomem        LearnSim without external memory: the same cards in the same order, one call each, but the student
                  lives only in the conversation
"""

from __future__ import annotations

import json
from functools import partial

from .cards import DEFAULT_CARDS, SLOTS, card, card_block, preamble
from .llm import STUDENT_MODEL, chat, parse_json
from .operators import map_to_option, option_letter, render_event

MCQ_FORMAT = (
    'Reply with a JSON object only: {"work": "<your working, as the student>", "answer": "<one option letter>"}'
)
FREE_FORMAT = (
    'Reply with a JSON object only: {"work": "<your working, as the student>", '
    '"result": "<your final answer, or \'I don\'t know\'>"}'
)
REPLY_FORMAT = 'Reply with a JSON object only: {"reply": "<the student\'s chat message>"}'


def history_text(it) -> str:
    h = it.get("history") or []
    return (" [When I studied it: " + "; ".join(f"day {x['day']}: {x['how']}" for x in h) + "]") if h else ""


def initial_items(memory: dict) -> list[dict]:
    return [it for s in ("short", "long") for it in memory.get(s, [])]


def accounts_text(memory: dict) -> str:
    """The information LearnSim starts from: every account with its learning history."""
    return (
        "\n".join(f'- About "{it["kc"]}": {it["account"]}{history_text(it)}' for it in initial_items(memory))
        or "- (nothing yet)"
    )


def render_events(events) -> str:
    return "\n".join(
        f"[day {e['time']}] ({e['content']})"
        if e["type"] == "time_passes"
        else f"[day {e['time']}] {e['source']} ({e['type']}): {e['content']}"
        for e in events
    )


class Baseline:
    """What the baselines share. free=True: answer from the question stem alone; the answer is then mapped to an option
    exactly as for LearnSim."""

    def __init__(self, sid, model, free):
        self.sid, self.model, self.free = sid, model, free
        self.day = self.step = 0

    def _nonce(self, tag):
        self.step += 1
        return f"{self.sid}|{self.step}|{tag}"

    def _chat(self, system, user, temperature, max_tokens, tag):
        r = chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            nonce=self._nonce(tag),
        )
        return r["content"], parse_json(r["content"]) or {}

    def _ask(self, task, fmt, tag, max_tokens=900):
        raise NotImplementedError

    def answer(self, task, day=None, stem=None, n_options=4):
        if day is not None:
            self.advance(day)
        if self.free and stem is not None:
            _, d = self._ask(stem, FREE_FORMAT, "ans")
            a, guessed = map_to_option(task, d.get("work"), d.get("result"), self._nonce("map"), n_options)
            return {"answer": a, "work": d.get("work"), "result": d.get("result"), "guessed": guessed}
        raw, d = self._ask(task, MCQ_FORMAT, "ans")
        return {"answer": option_letter(d.get("answer")), "work": d.get("work"), "raw": raw[:1500]}

    def reply(self, task, context="", style=""):
        raw, d = self._ask(
            (context + "\n" if context else "") + task, REPLY_FORMAT + (("\n" + style) if style else ""), "rep", 500
        )
        return {"reply": d.get("reply") or raw[:500]}

    def end_session(self):
        pass


class PromptStudent(Baseline):
    """B-prompt: the standard prompting simulator. Events are kept as a transcript in the prompt."""

    def __init__(self, memory, sid, model=STUDENT_MODEL, cards=None, free=False, extra_system=""):
        super().__init__(sid, model, free)
        self.system = (
            "You are role-playing a secondary-school maths student. Stay in character: answer as this "
            "student would, with this student's knowledge and mistakes, not as an expert.\n\n"
            "How the student describes their own understanding:\n"
            + accounts_text(memory)
            + (("\n\n" + extra_system) if extra_system else "")
        )
        self.events: list[dict] = []

    def advance(self, day):
        if day > self.day:
            self.events.append(
                {"time": day, "type": "time_passes", "source": "clock", "content": f"{day - self.day} days pass"}
            )
            self.day = day

    def learn(self, event):
        self.advance(event.get("time", self.day))
        self.events.append(event)

    def _ask(self, task, fmt, tag, max_tokens=900):
        hist = render_events(self.events)
        user = (
            f"What has happened so far (in order):\n{hist}\n\n" if hist else ""
        ) + f"[day {self.day}] Now: {task}\n\n{fmt}"
        return self._chat(self.system, user, 0.7, max_tokens, tag)

    def answer(self, task, day=None, stem=None, n_options=4):
        r = super().answer(task, day, stem, n_options)
        self.events.append(
            {
                "time": self.day,
                "type": "own_response",
                "source": "student",
                "content": f"Answered: {r['result'] if 'result' in r else r['answer']}",
            }
        )
        return r


class CardPromptStudent(PromptStudent):
    """B-cardprompt: the rules and first-person texts of all cards in the role-play prompt."""

    def __init__(self, memory, sid, model=STUDENT_MODEL, cards=None, free=False):
        chosen, rules = {**DEFAULT_CARDS, **(cards or {})}, []
        for slot in SLOTS:
            c = card(chosen[slot])
            rules.append(
                f'[{slot}] {c["rule"].strip()}\nIn the student\'s words: "{(c.get("first_person") or "").strip()}"'
            )
        super().__init__(
            memory,
            sid,
            model,
            free=free,
            extra_system=(
                "This student learns and answers according to the following mechanisms. Follow them when you "
                "decide what the student now knows and how they answer:\n\n" + "\n\n".join(rules)
            ),
        )


class MemStudent(Baseline):
    """B-mem: external notes without cards. The LLM updates and uses them as it sees fit."""

    note_tokens = 1500  # reply limit of a note update

    def __init__(self, memory, sid, model=STUDENT_MODEL, cards=None, free=False):
        super().__init__(sid, model, free)
        self.notes = {it["kc"]: it["account"] + history_text(it) for it in initial_items(memory)}

    def _update(self, event_text):
        system = (
            "You maintain the memory notes of a simulated secondary-school maths student. The notes are the "
            "student's own first-person accounts of each topic. Update the notes to reflect the event below, "
            "as you think a real student would be affected. Return all notes."
        )
        user = (
            f"CURRENT NOTES (JSON, topic -> account):\n{json.dumps(self.notes, ensure_ascii=False, indent=1)}\n\n"
            f'EVENT:\n{event_text}\n\nReply with a JSON object only: {{"notes": {{"<topic>": "<account>", ...}}}}'
        )
        _, d = self._chat(system, user, 0.3, self.note_tokens, "upd")
        if isinstance(d.get("notes"), dict) and d["notes"]:
            self.notes = {str(k): str(v) for k, v in d["notes"].items()}

    def advance(self, day):
        if day > self.day:
            self._update(f"[day {day}] {day - self.day} days pass since the last event.")
            self.day = day

    def learn(self, event):
        self.advance(event.get("time", self.day))
        self._update(f"[day {event['time']}] {event['source']} ({event['type']}): {event['content']}")

    def _ask(self, task, fmt, tag, max_tokens=900):
        system = (
            "You are role-playing a secondary-school maths student. Your memory notes (your own accounts of "
            "each topic) are below; use them however you judge best to answer as this student would.\n\n"
            + "\n".join(f'- About "{k}": {v}' for k, v in self.notes.items())
        )
        return self._chat(system, f"[day {self.day}] {task}\n\n{fmt}", 0.7, max_tokens, tag)


IN_CONTEXT = """You simulate, inside this conversation, how one secondary-school student's understanding changes and how the
student then answers. The student's accounts below are the starting point. An account is the student's own first-person
description of how they understand a knowledge component (KC): the methods and examples they remember, any faulty ideas
they believe, where they feel unsure, and how they feel about the topic.

Each message gives one event or task and one mechanism card. Apply that card to the student as they stand at this point
of the conversation. Follow the card exactly, and do not apply any learning rule of your own. When you write or rewrite
an account, keep it in the student's voice, and use only what is in the event or already in the account: never add your
own knowledge of the subject. In particular, never write an answer, a method, a step or a reason that neither the event
nor the account states, even if you know it. Keep each account under 180 words.

THE STUDENT'S ACCOUNTS AT THE START:
"""


class InContextStudent(Baseline):
    """LS-nomem: LearnSim's cards, order and number of steps, with the state kept in the conversation only. Every earlier
    account and event stays visible, and nothing restricts what a step may change."""

    def __init__(self, memory, sid, model=STUDENT_MODEL, cards=None):
        super().__init__(sid, model, free=True)
        self.cards = {**DEFAULT_CARDS, **(cards or {})}
        self.notes = {it["kc"]: it["account"] for it in initial_items(memory)}
        self.msgs = [{"role": "system", "content": IN_CONTEXT + accounts_text(memory)}]

    def _turn(self, slot, body, fmt, temperature, max_tokens):
        user = (
            f"CURRENT TIME: day {self.day}\n\n{preamble()['duties'][slot].strip()}\n\n{card_block(self.cards[slot])}"
            f"\n\n{body}\n\nApply the mechanism card now. Reply with a JSON object only: {fmt}"
        )
        self.msgs.append({"role": "user", "content": user})
        r = chat(
            self.msgs, model=self.model, temperature=temperature, max_tokens=max_tokens, nonce=self._nonce(slot[:3])
        )
        self.msgs.append({"role": "assistant", "content": r["content"]})
        return parse_json(r["content"]) or {}

    def _memory_step(self, slot, event):
        d = self._turn(
            slot,
            render_event(event),
            '{"reasoning": "<one or two sentences>", "accounts": {"<KC>": "<the full account after this step>"}} '
            "(list only the accounts that this step changes or adds; an empty object if it changes nothing)",
            0.3,
            1200,
        )
        if isinstance(d.get("accounts"), dict):
            self.notes.update({str(k): str(v) for k, v in d["accounts"].items() if v})

    def advance(self, day):
        if day <= self.day:
            return
        event = {
            "time": day,
            "type": "time_passes",
            "source": "clock",
            "content": f"Time passes from day {self.day} to day {day} ({day - self.day} days).",
        }
        self.day = day
        self._memory_step("forgetting", event)

    def end_session(self):
        self._memory_step(
            "consolidation",
            {"time": self.day, "type": "session_end", "source": "clock", "content": "The session ends."},
        )

    def learn(self, event):
        self.advance(event.get("time", self.day))
        if not event.get("kc") or event["kc"] in self.notes:  # as in LearnSim: revision needs an existing account
            self._memory_step("revision", event)
        self._memory_step("encoding", event)

    def answer(self, task, day=None, stem=None, n_options=4):
        if day is not None:
            self.advance(day)
        shown = stem or task
        self._turn(
            "retrieval",
            f"TASK:\n{shown}",
            '{"reasoning": "<one or two sentences>", "recalled": ["<KC>", ...]} (an empty list means "nothing recalled")',
            0.3,
            600,
        )
        last = (
            "\"result\": \"<the student's final answer, or 'I don't know'>\""
            if stem
            else '"answer": "<one option letter>"'
        )
        d = self._turn(
            "execution",
            preamble()["executor"].strip() + f"\n\nTASK:\n{shown}",
            '{"work": "<the student\'s work, step by step, citing the account used>", ' + last + "}",
            0.7,
            900,
        )
        if stem is None:
            return {"answer": option_letter(d.get("answer")), "work": d.get("work")}
        a, guessed = map_to_option(task, d.get("work"), d.get("result"), self._nonce("map"), n_options)
        return {"answer": a, "work": d.get("work"), "result": d.get("result"), "guessed": guessed}


BASELINES = {
    "B-prompt": PromptStudent,
    "B-prompt-free": partial(PromptStudent, free=True),
    "B-mem": MemStudent,
    "B-mem-free": partial(MemStudent, free=True),
    "B-cardprompt": CardPromptStudent,
    "B-cardprompt-free": partial(CardPromptStudent, free=True),
    "LS-nomem": InContextStudent,
}
