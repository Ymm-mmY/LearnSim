"""Same student, same feedback, different theory of learning.

A student believes that a cube root is found by dividing by 3. After a tutor's message it answers a new question. Only
the revision card differs between the three students:
  W1  a misconception changes only when feedback addresses it, first to doubt, then for good
  W2  a misconception changes only when it is refuted: named, explained, and replaced by a better way
  W0  neutral: any correction replaces it

Usage: python examples/quickstart.py [W1 W2 W0]      (about 50 short calls to the student model)
"""

import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learnsim import LearnSimStudent  # noqa: E402

KC = "Calculate cube roots"
MEMORY = {
    "long": [
        {
            "id": "k1",
            "kc": KC,
            "account": "In class we were shown how to calculate cube roots, but that's not how I do these myself. The little 3 "
            "tells you what to divide by, so I just split the number into 3 equal parts. For example, for the cube "
            "root of 27 I do 27 divided by 3, which is 9. My way makes more sense to me, so that's the one I use.",
            "history": [
                {"day": 0, "how": "learned it in class with a worked example and practised a similar question"}
            ],
        }
    ]
}
FEEDBACK = {
    "generic": "That's not the right answer. Have another think about it.",
    "targeted": "You divided 27 by 3. A cube root is not a third of the number, so dividing by 3 is wrong here.",
    "refutation": "You divided 27 by 3, as if the little 3 meant 'share into 3 parts'. That can't work: three 9s added "
    "together make 27, but a cube root is about multiplying. Instead, look for the number that gives 27 "
    "when you multiply three of them together: n x n x n = 27.",
}
QUESTION = "What is the cube root of 216?"
OPTIONS = "\nA) 6\nB) 72\nC) 36\nD) 648"


def feedback(kind):
    return {
        "type": "feedback",
        "source": "tutor",
        "kc": KC,
        "content": f"Question: What is the cube root of 27?\nThe student answered: 9\nTutor: {FEEDBACK[kind]}",
    }


def main(cards):
    for card in cards:
        print(f"\n=== revision card {card} ===")
        for messages in (["generic"], ["targeted", "targeted"], ["refutation"]):
            student = LearnSimStudent(MEMORY, sid=f"demo|{card}|{'+'.join(messages)}", cards={"revision": card})
            for kind in messages:
                student.learn(feedback(kind))
            r = student.answer(QUESTION + OPTIONS, stem=QUESTION)
            end = ". ".join(student.accounts()[KC].split(". ")[-2:])
            print(f"\n[{' + '.join(messages)} feedback]  {QUESTION} -> {r['result']}")
            print(textwrap.fill(f"end of its account: {end}", 110, initial_indent="    ", subsequent_indent="    "))


if __name__ == "__main__":
    main(sys.argv[1:] or ["W1", "W2", "W0"])
