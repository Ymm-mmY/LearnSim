"""LearnSim: simulated students whose learning is governed by exchangeable theories of learning.

>>> from learnsim import LearnSimStudent
>>> student = LearnSimStudent(memory, sid="demo", cards={"revision": "W2"})
>>> student.learn(event); student.advance(day=7); student.answer("What is the cube root of 216?")
"""

from .cards import DEFAULT_CARDS, SLOTS, card
from .memory import Memory
from .students import LearnSimStudent, make_student

__all__ = ["DEFAULT_CARDS", "SLOTS", "LearnSimStudent", "Memory", "card", "make_student"]
