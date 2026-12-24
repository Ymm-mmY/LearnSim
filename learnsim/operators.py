"""Card execution: one LLM call applies one card to the student's memory or to a task.

memory_operator     encoding, revision, consolidation, forgetting: read the event and the items, return operations
retrieval_operator  choose which accounts a task brings to mind; they are copied verbatim into working memory
execution_operator  answer from working memory alone
map_to_option       measurement, not part of the student: match a free answer to an answer option
"""

from __future__ import annotations

import copy
import hashlib

from .cards import card, card_block, preamble
from .llm import STUDENT_MODEL, chat, parse_json
from .memory import Memory

OP_FORMATS = {
    "write": '{"op": "write", "kc": "<KC>", "account": "<full new account>", "how": "<history entry>"}',
    "rewrite": '{"op": "rewrite", "item": "<item id>", "account": "<full new account>", "how": "<history entry, optional>"}',
    "append_history": '{"op": "append_history", "item": "<item id>", "how": "<history entry>"}',
    "move": '{"op": "move", "item": "<item id>", "to": "long"}',
}
WORK = '"work": "<the student\'s work, step by step, citing the account used>"'
OUTPUT = {  # output format of an answer, by mode
    "options": "{" + WORK + ', "answer": "<one option letter>"}',
    "stem": "{" + WORK + ", \"result\": \"<the student's final answer, or 'I don't know'>\"}",
    "dialog": '{"work": "<brief private note on what the student draws on>", "reply": "<the student\'s chat message>"}',
}
MAP_PROMPT = """A student wrote an answer to a multiple-choice question without seeing the options. Decide which
option the student's answer corresponds to. Match the student's own final answer, not the correct answer:
treat mathematically equivalent forms as the same. If the student gave no final answer, or it matches none
of the options, reply "none".

QUESTION AND OPTIONS:
{question}

STUDENT'S WORKING:
{work}

STUDENT'S FINAL ANSWER: {result}

Reply with JSON only: {{"option": "<letter or none>"}}"""


def _call(system, user, model, temperature, max_tokens, nonce):
    r = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        nonce=nonce,
    )
    return r["content"], parse_json(r["content"]) or {}


def render_event(ev: dict) -> str:
    lines = [
        f"  time: day {ev.get('time', 0)}",
        f"  type: {ev.get('type', 'event')}",
        f"  source: {ev.get('source', 'tutor')}",
    ]
    if ev.get("kc"):
        lines.append(f"  KC: {ev['kc']}")
    lines.append("  content:\n" + "\n".join("    " + x for x in str(ev.get("content", "")).splitlines()))
    return "EVENT\n" + "\n".join(lines)


def render_recalled(items) -> str:
    return "\n".join(f'[{it["id"]}] KC: {it["kc"]}\n  account: "{it["account"]}"' for it in items) or "nothing recalled"


def memory_operator(
    mem: Memory,
    slot: str,
    card_id: str,
    event: dict,
    items: list,
    nonce: str,
    include_fp: bool = True,
    model: str = STUDENT_MODEL,
    temperature: float = 0.3,
    fp_override: str | None = None,
) -> dict:
    """Apply a learning card to the given items for one event; permitted operations change `mem`."""
    allowed, P = card(card_id)["ops"], preamble()
    formats = (
        "\n".join(f"  {OP_FORMATS[o]}" for o in allowed if o in OP_FORMATS) or "  (this card may not change memory)"
    )
    system = (
        P["operator"].strip()
        + "\n\n"
        + P["duties"][slot].strip()
        + "\n\n"
        + f"ALLOWED OPERATIONS: {', '.join(sorted(allowed))}\nOperation formats:\n{formats}\n"
        + 'OUTPUT FORMAT: {"reasoning": "<one or two sentences>", "operations": [ ... ]}\n\n'
        + card_block(card_id, include_fp, fp_override)
    )
    user = (
        f"CURRENT TIME: day {mem.day}\n\nMEMORY ITEMS (relevant to this mechanism):\n{mem.render(items)}\n\n"
        f"{render_event(event)}\n\nApply the mechanism card now. Reply with the JSON object only."
    )
    raw, d = _call(system, user, model, temperature, 1200, nonce)
    ops = d.get("operations") or []
    ok = bool(d) and isinstance(d.get("operations", []), list)
    ops = ops if isinstance(ops, list) else []
    applied = [
        mem.apply(op, set(allowed), card_id, slot, str(event.get("content", ""))) for op in ops if isinstance(op, dict)
    ]
    return {
        "slot": slot,
        "card": card_id,
        "reasoning": d.get("reasoning"),
        "ops": ops,
        "applied": applied,
        "parse_ok": ok,
        "raw": raw[:2000],
    }


def retrieval_operator(
    mem: Memory,
    card_id: str,
    task: str,
    nonce: str,
    include_fp: bool = True,
    model: str = STUDENT_MODEL,
    temperature: float = 0.3,
    fp_override: str | None = None,
) -> dict:
    """Fill working memory with the accounts that the task brings to mind. The LLM only names items; the framework
    copies their text, so retrieval can select but never rewrite what the student remembers."""
    P = preamble()
    system = (
        P["operator"].strip()
        + "\n\n"
        + P["duties"]["retrieval"].strip()
        + "\n\n"
        + f"ALLOWED OPERATIONS: {', '.join(card(card_id)['ops'])}\n"
        'OUTPUT FORMAT: {"reasoning": "<one or two sentences>", "recalled": ["<item id>", ...]}  '
        '(an empty list means "nothing recalled"; recalled accounts are copied exactly as stored)\n\n'
        + card_block(card_id, include_fp, fp_override)
    )
    user = (
        f"CURRENT TIME: day {mem.day}\n\nMEMORY ITEMS:\n{mem.render()}\n\nTASK:\n{task}\n\n"
        "Apply the mechanism card now. Reply with the JSON object only."
    )
    raw, d = _call(system, user, model, temperature, 600, nonce)
    ids = [i for i in (d.get("recalled") or []) if isinstance(i, str)]
    recalled = []
    for i in ids:
        _, it = mem.find(i)
        if it is not None and it not in recalled:
            recalled.append(it)
    mem.stores["work"] = copy.deepcopy(recalled)
    mem.audit.append(
        {"day": mem.day, "card": card_id, "slot": "retrieval", "op": {"op": "recall", "items": ids}, "accepted": True}
    )
    return {
        "slot": "retrieval",
        "card": card_id,
        "recalled": [it["id"] for it in recalled],
        "reasoning": d.get("reasoning"),
        "parse_ok": "recalled" in d,
        "raw": raw[:1500],
    }


def execution_operator(
    mem: Memory,
    card_id: str,
    task: str,
    nonce: str,
    include_fp: bool = True,
    mode: str = "mcq",
    context: str = "",
    model: str = STUDENT_MODEL,
    temperature: float = 0.7,
    style: str = "",
    stem: str | None = None,
    n_options: int = 4,
    fp_override: str | None = None,
) -> dict:
    """Produce the student's response from working memory only.
    mode="mcq"     `task` is a question with options. If `stem` is given, the student sees only the stem and its free
                   answer is mapped to an option afterwards.
    mode="dialog"  `task` is what the student replies to, `context` the conversation so far."""
    P = preamble()
    shape = "dialog" if mode != "mcq" else "options" if stem is None else "stem"
    system = (
        P["executor"].strip()
        + "\n\n"
        + P["duties"]["execution"].strip()
        + "\n\nOUTPUT FORMAT: "
        + OUTPUT[shape]
        + "\n\n"
        + card_block(card_id, include_fp, fp_override)
        + (("\n\n" + style.strip()) if style else "")
    )
    user = (
        f"RECALLED ACCOUNTS:\n{render_recalled(mem.stores['work'])}\n\n"
        + (f"{context}\n\n" if context else "")
        + f"TASK:\n{stem if shape == 'stem' else task}\n\nReply with the JSON object only."
    )
    raw, d = _call(system, user, model, temperature, 900, nonce)
    mem.audit.append({"day": mem.day, "card": card_id, "slot": "execution", "op": {"op": "answer"}, "accepted": True})
    out = {"slot": "execution", "card": card_id, "work": d.get("work"), "parse_ok": bool(d), "raw": raw[:2000]}
    if shape == "options":
        out["answer"] = option_letter(d.get("answer"))
    elif shape == "stem":
        out["result"] = d.get("result")
        out["answer"], out["guessed"] = map_to_option(task, d.get("work"), d.get("result"), nonce, n_options)
    else:
        out["reply"] = d.get("reply") or raw[:500]
    return out


def option_letter(x) -> str | None:
    a = str(x or "").strip().upper()[:1]
    return a if a and a in "ABCD" else None


def map_to_option(
    question_with_options: str, work: str, result: str, nonce: str, n_options: int, model: str = STUDENT_MODEL
) -> tuple[str, bool]:
    """Match a free answer to an option. Returns (letter, guessed): an answer that matches no option, such as
    "I don't know", is scored as a uniformly random guess. Always done by the default student model."""
    r = chat(
        [
            {
                "role": "user",
                "content": MAP_PROMPT.format(
                    question=question_with_options, work=work or "", result=result or "(none)"
                ),
            }
        ],
        model=model,
        temperature=0.0,
        max_tokens=100,
        nonce=nonce + "|map",
    )
    letters = "ABCD"[:n_options]
    o = str((parse_json(r["content"]) or {}).get("option", "")).strip().upper()[:1]
    if o and o in letters:
        return o, False
    return letters[int(hashlib.sha256(nonce.encode()).hexdigest(), 16) % n_options], True
