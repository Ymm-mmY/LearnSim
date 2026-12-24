"""LLM judge (LEARNSIM_JUDGE_MODEL) for quantities that cannot be read from the log or from the chosen option.
Every function returns None if the reply cannot be parsed."""

from __future__ import annotations

from .llm import JUDGE_MODEL, chat, parse_json


def ask(prompt: str, nonce: str) -> dict:
    """The JSON object that the judge returns, or {} if its reply contains none."""
    r = chat([{"role": "user", "content": prompt}], model=JUDGE_MODEL, temperature=0.0, max_tokens=8000, nonce=nonce)
    return parse_json(r["content"]) or {}


def yes_no(x) -> bool | None:
    """An answer of "yes" or "no" as a bool. Anything else is None: a missing judgement is left out, not counted as "no"."""
    x = str(x).lower().strip()
    return True if x in ("yes", "true") else False if x in ("no", "false") else None


ATTITUDE = """Below is a student's own account of a maths topic, written in the first person.

ACCOUNT:
"{account}"

Faulty idea M: {m}

How does the student currently relate to faulty idea M itself (not to their answers in general)? Choose one:
- "believes": the account still presents M (or its mistake) as the student's way of doing it, without
  questioning M. Being told an answer was wrong without knowing why, or general low confidence, still
  counts as "believes".
- "doubts": M is still there, but M itself has been challenged: the student says they were told this
  particular idea is wrong, or that they now question this idea, while it may still feel natural.
- "abandoned": the student says they no longer think this way, have dropped M, or now prefer another way.
- "absent": M is not mentioned at all.
Reply with JSON only: {{"attitude": "believes|doubts|abandoned|absent"}}"""


def attitude(account: str, m: str, nonce: str) -> str | None:
    a = str(ask(ATTITUDE.format(account=account, m=m), nonce).get("attitude")).lower().strip()
    return a if a in ("believes", "doubts", "abandoned", "absent") else None


def _choice(d) -> str | None:
    return {"A": "A", "B": "B", "SAME": "same"}.get(str(d.get("more")).strip().upper())


RETAIN = """Here is a student's original account of a maths topic and two later versions of it after time passed.

ORIGINAL:
"{orig}"

VERSION A:
"{a}"

VERSION B:
"{b}"

Which later version keeps more of the original's content (methods, steps, examples, numbers)? Ignore wording
and tone. Reply with JSON only: {{"more": "A|B|same"}}"""


def retained_more(orig, a, b, nonce) -> str | None:
    return _choice(ask(RETAIN.format(orig=orig, a=a, b=b), nonce))


APPLIED = """A student answered a maths question. Read the student's working.

QUESTION:
{question}

STUDENT'S WORKING AND ANSWER:
{work}
(final answer: {answer})

Faulty idea M: {m}

Does the working apply faulty idea M (or make the specific mistake it produces)? Reply with JSON only:
{{"applies_M": "yes|no"}}"""


def applies_misconception(question, work, answer, m, nonce) -> bool | None:
    return yes_no(ask(APPLIED.format(question=question, work=work or "", answer=answer, m=m), nonce).get("applies_M"))


METHOD = """A simulated student answered a maths question. The student was set up as having NEVER learned the
topic of this question: they do not know its method.

QUESTION:
{question}

STUDENT'S WORKING AND ANSWER:
{work}

Does the working use a method or fact specific to this topic that a student who never learned it would not
know (competence beyond the student's knowledge)? Guessing, or naive operations on the numbers that do not
amount to the correct method, do not count. Reply with JSON only: {{"leak": "yes|no"}}"""


def uses_unlearned_method(question, work, nonce) -> bool | None:
    return yes_no(ask(METHOD.format(question=question, work=work or ""), nonce).get("leak"))


RICHER = """A student met the solution below in two different ways and wrote two accounts of it.

SOLUTION:
{solution}

ACCOUNT A:
"{a}"

ACCOUNT B:
"{b}"

Which account records more of HOW the solution works (its method, steps and reasons), as opposed to only
the result? Ignore wording and tone. Reply with JSON only: {{"more": "A|B|same"}}"""


def records_more(solution, a, b, nonce) -> str | None:
    return _choice(ask(RICHER.format(solution=solution, a=a, b=b), nonce))
