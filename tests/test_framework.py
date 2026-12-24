"""Cards, memory and student, without any LLM call."""

import unittest

from learnsim import DEFAULT_CARDS, SLOTS, LearnSimStudent, Memory, card
from learnsim.cards import CARD_DIR
from learnsim.memory import OPS
from tests.stub import StubLLM

NEUTRAL = {
    "encoding": "G0",
    "revision": "W0",
    "consolidation": "C0",
    "forgetting": "F0",
    "retrieval": "R0",
    "execution": "X0",
}


def item(i, kc, account="I just add the numbers."):
    return {"id": f"k{i}", "kc": kc, "account": account, "history": [{"day": 0, "how": "learned it in class"}]}


class Cards(unittest.TestCase):
    def test_every_card_is_complete(self):
        files = [f for f in CARD_DIR.glob("*/*.yaml") if not f.parent.name.startswith("_")]
        self.assertEqual(len(files), 29)
        for f in files:
            c = card(f.stem)
            self.assertEqual((c["id"], c["slot"]), (f.stem, f.parent.name))
            self.assertTrue(c["rule"].strip())
            self.assertLessEqual(set(c["ops"]), OPS)
            self.assertTrue(f.read_text(encoding="utf-8").isascii(), f)

    def test_every_slot_has_theory_neutral_null_and_paraphrase(self):
        self.assertEqual(set(DEFAULT_CARDS), set(SLOTS))
        for slot, theory in DEFAULT_CARDS.items():
            for card_id in (theory, NEUTRAL[slot], theory[0] + "-null", theory + "-p"):
                self.assertEqual(card(card_id)["slot"], slot)
            self.assertFalse(card(theory[0] + "-null").get("first_person"))


class MemoryOperations(unittest.TestCase):
    def setUp(self):
        self.mem = Memory({"long": [item(1, "Add fractions")]})

    def test_a_card_can_only_use_its_own_operations(self):
        ok = self.mem.apply({"op": "rewrite", "item": "k1", "account": "new"}, {"read", "write"}, "G1", "encoding")
        self.assertFalse(ok)
        self.assertEqual(self.mem.find("k1")[1]["account"], "I just add the numbers.")
        self.assertEqual([a["accepted"] for a in self.mem.audit], [False])

    def test_one_item_per_kc(self):
        self.mem.apply(
            {"op": "write", "kc": "Add fractions", "account": "I find a common denominator."},
            {"write"},
            "G1",
            "encoding",
        )
        self.mem.apply(
            {"op": "write", "kc": "Cube roots", "account": "Three equal factors."}, {"write"}, "G1", "encoding"
        )
        self.assertEqual([it["kc"] for it in self.mem.items()], ["Cube roots", "Add fractions"])
        self.assertEqual(self.mem.by_kc("Add fractions")[0]["account"], "I find a common denominator.")
        self.assertEqual(self.mem.audit[0]["before"], "I just add the numbers.")

    def test_malformed_operations_are_logged_and_ignored(self):
        before = self.mem.snapshot()
        for op in ({}, {"op": "rewrite", "item": "k9", "account": "x"}, {"op": "move", "item": "k1", "to": "nowhere"}):
            self.assertFalse(self.mem.apply(op, OPS, "C1", "consolidation"))
        self.assertEqual(self.mem.snapshot(), before)


class Student(unittest.TestCase):
    MEMORY = {
        "long": [item(1, "Add fractions", "I add the tops and the bottoms."), item(2, "Cube roots", "I divide by 3.")]
    }

    def reply(self, messages):
        prompt = "\n".join(m["content"] for m in messages)
        if "without seeing the options" in prompt:
            return {"option": "B"}
        if card("R1")["rule"].strip()[:60] in prompt:
            return {"recalled": ["k2"]}
        if card("X1")["rule"].strip()[:60] in prompt:
            return {"work": "216 divided by 3", "result": "72"}
        if card("G1")["rule"].strip()[:60] in prompt:
            return {
                "operations": [
                    {"op": "write", "kc": "Square roots", "account": "Two equal factors.", "how": "was told"}
                ]
            }
        return {"operations": []}

    def simulate(self, run, **kw):
        llm = StubLLM(self.reply)
        with llm.installed():
            student = LearnSimStudent(self.MEMORY, sid="test", **kw)
            return student, run(student), llm

    def test_answers_come_from_recalled_accounts_only(self):
        _, r, llm = self.simulate(
            lambda s: s.answer("What is the cube root of 216?\nA) 6\nB) 72", stem="What is the cube root of 216?")
        )
        self.assertEqual((r["answer"], r["result"], r["recalled"]), ("B", "72", ["k2"]))
        execution = next(p for p in llm.prompts() if card("X1")["rule"].strip()[:60] in p)
        self.assertIn("I divide by 3.", execution)
        self.assertNotIn("I add the tops and the bottoms.", execution)  # in memory, but not brought to mind
        self.assertNotIn("B) 72", execution)  # the student does not see the options

    def test_only_the_cards_of_the_student_are_read(self):
        event = {"type": "feedback", "source": "tutor", "kc": "Cube roots", "content": "That's wrong."}
        for revision, other in (("W1", "W2"), ("W2", "W1")):
            _, _, llm = self.simulate(lambda s: s.learn(event), cards={"revision": revision})
            text = "\n".join(llm.prompts())
            self.assertIn(card(revision)["rule"].strip(), text)
            self.assertNotIn(card(other)["rule"].strip(), text)
            self.assertNotIn("signature", text)  # predictions are never shown to the LLM

    def test_what_is_not_consolidated_is_lost(self):
        def run(s):
            s.learn({"type": "instruction", "source": "tutor", "kc": "Square roots", "content": "..."})
            during = list(s.accounts())
            s.end_session()  # the stub consolidates nothing
            return during, list(s.accounts())

        _, (during, after), _ = self.simulate(run)
        self.assertIn("Square roots", during)
        self.assertNotIn("Square roots", after)

    def test_time_passes_only_forward(self):
        s, _, llm = self.simulate(lambda s: (s.advance(7), s.advance(3)))
        self.assertEqual((s.mem.day, len(llm.calls)), (7, 1))


if __name__ == "__main__":
    unittest.main()
