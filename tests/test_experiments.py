"""Data, experiment units, outcomes and statistics, without any LLM call."""

import unittest
from unittest import mock

import httpx

from experiments import common as C
from experiments import prespecified, rq1, rq2, rq3
from learnsim import judge, llm
from learnsim.llm import parse_json


class Data(unittest.TestCase):
    def test_anchors(self):
        self.assertEqual((len(C.anchors("dev", ())), len(C.anchors("test", ()))), (36, 143))
        self.assertEqual(len(C.anchors("test")), 116)  # all feedback messages confirmed
        dev, test = ({C.kc(q) for q in C.anchors(s, ())} for s in ("dev", "test"))
        self.assertEqual((len(test), dev & test), (105, set()))  # no construct in both splits

    def test_no_test_question_in_an_initial_memory(self):
        for q in C.anchors("test", ()):
            text = " ".join(it["account"] for state in ("S-know", "S-mis", "S-none") for it in C.m0(q, state)["long"])
            for tested in (q, C.meta(q)["iso_know"], C.meta(q)["iso_mis"]):
                self.assertNotIn(C.questions.item(tested)["stem"].strip(), text)

    def test_feedback_events_do_not_show_the_options(self):
        for q in C.anchors("test"):
            self.assertNotIn("\nA) ", C.fb_event(q, "generic")["content"])


class Units(unittest.TestCase):
    def test_size_of_the_test_run(self):
        cells = [(p, c, k) for p, conditions in rq2.PARADIGMS.items() for c, kinds in conditions.items() for k in kinds]
        units = rq2.make_units(cells, "test")
        self.assertEqual(len(units), 16731)
        self.assertEqual(len({u["uid"] for u in units}), len(units))
        self.assertEqual(len({u["qid"] for u in rq3.units_a("test")}), 45)
        self.assertEqual(len({u["qid"] for u in rq1.units("test", 30) if u["test"] == "revision"}), 30)


class Outcomes(unittest.TestCase):
    def test_a_lucky_guess_is_not_recall(self):
        q = C.anchors("test")[0]
        row = {"qid": q, "test": {"correct": True, "guessed": True, "chose_mid": None, "chance": 0.25}}
        self.assertEqual(
            {k: C.outcomes(row)[k] for k in ("correct", "recall", "dk")}, {"correct": 1, "recall": 0, "dk": 1}
        )

    def test_missing_judgements_are_not_a_no(self):
        self.assertEqual(
            [judge.yes_no(x) for x in ("Yes", "no", True, None, "", "unclear")], [True, False, True, None, None, None]
        )
        self.assertIsNone(parse_json('{"answer": "ye'))
        self.assertEqual(parse_json('So: {"a": {"b": 1}} done'), {"a": {"b": 1}})


class Statistics(unittest.TestCase):
    def test_bootstrap(self):
        qs = C.anchors("test", ())
        est, lo, hi, n = C.boot({q: i % 2 for i, q in enumerate(qs)})
        self.assertEqual(n, 143)
        self.assertTrue(lo < est < hi and 0.05 < hi - lo < 0.25)
        self.assertEqual(C.boot({q: 1.0 for q in qs})[:3], [1.0, 1.0, 1.0])

    def test_holm(self):
        self.assertEqual(prespecified.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


class Client(unittest.TestCase):
    def test_a_reply_cut_off_while_reasoning_is_requested_again(self):
        replies, limits = iter([("length", '{"a'), ("stop", '{"a": 1}')]), []

        def stream(url, key, body):
            limits.append(body["max_tokens"])
            reason, text = next(replies)
            return {"content": text, "usage": None, "finish_reason": reason}

        store = mock.Mock(get=lambda key: None)
        with mock.patch.multiple(llm, _stream=stream, STORE=store, _endpoint=lambda m: ("", "")):
            self.assertEqual(llm.chat([], model="glm-5.3")["content"], '{"a": 1}')
        self.assertLess(limits[0], limits[1])
        self.assertEqual(store.put.call_count, 1)

    def test_a_wrong_key_is_not_retried(self):
        def stream(url, key, body):
            r = httpx.Response(401, text="invalid key", request=httpx.Request("POST", "http://localhost"))
            r.raise_for_status()

        with mock.patch.multiple(
            llm, _stream=stream, STORE=mock.Mock(get=lambda key: None), _endpoint=lambda m: ("", "")
        ):
            with self.assertRaisesRegex(RuntimeError, "401"):
                llm.chat([], model="any")


if __name__ == "__main__":
    unittest.main()
