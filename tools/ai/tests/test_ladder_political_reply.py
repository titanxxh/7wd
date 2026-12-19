"""Frozen search experiment. All deals here are public regression examples."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyspiel

from tools.ai.ladder.layout.games import chance_action
from tools.ai.ladder.layout.streams import Replay
from tools.ai.ladder.political_reply.audit import check_replies
from tools.ai.ladder.political_reply.matches import admission
from tools.ai.ladder.political_reply.probes import (
    AnswerCheck, clustered_interval, continue_defense, gate, measure, signature,
)
from tools.ai.ladder.political_reply.questions import classify, deals
from tools.ai.ladder.political_reply.rules import answers, lines, public_decrees
from tools.ai.ladder.political_reply.stages import complete, identity, pilot, speed_deals
from tools.ai.ladder.rollouts import _ladder
from tools.ai.ladder.s3a.audit import POLITICAL_REPLY, verify_root, verify_tree
from tools.ai.ladder.s3a.diagnosis import REPEATS


class NoModel:
    def add(self, s, legal, logits, value):
        if s.legal_actions() != legal or len(legal) != len(logits):
            raise ValueError("misaligned proposal")


def incident():
    # S3b, Search 768 seat 1 against OneStep. Regenerate all 274 chance
    # actions from the deal stream. End immediately before discarding 80.
    decisions = [13,3819,1,11,6,0,8,1398,100,2325,3818,19,31,515,34,118,1904,32,
                 23,1882,38,22,112,1887,127,1939,28,20,102,2325,3822,24,103,
                 2325,3820,124,131,120,1956,39,35,186,18,17,49,2070,2252,2257,3821]
    s = pyspiel.load_game("seven_wonders_duel").new_initial_state()
    actions = iter(decisions)
    for _ in range(323):
        a = chance_action(Replay, s, 202612160590)[1] if s.is_chance_node() else next(actions)
        s.apply_action(a)
    return s


def probe(s, policy):
    # Guarantee a visit to the dangerous discard. No forced candidate or
    # modified logits are used by the actual experiment.
    batch = _ladder.SearchBatch([s], [17], [1], policy, policy, 1, True, True)
    prediction = None
    while (request := batch.step(prediction)) is not None:
        legal = request[1]
        z = np.zeros((1, legal.shape[1]+1), dtype=np.float32)
        if prediction is None:
            z[0, np.where(legal[0] == 188)[0]] = 20
        prediction = z
    return json.loads(batch.finish()[0][0])["rows"][0]


class PoliticalReplyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = incident()
        cls.row = probe(cls.state, "political")

    def test_incident(self):
        s = self.state
        self.assertEqual(s.current_player(), 1)
        self.assertEqual(public_decrees(s.observation_tensor(1)), 6)
        q = classify(s, Counter())
        self.assertIn((99, 2325, 3817), q["danger"][188])
        self.assertTrue({(97, 3821), (97, 3822)} <= set(q["safe"]))
        self.assertEqual(answers(s)["danger"], q["danger"])
        self.assertFalse(list(lines(s.child(188), max_choices=2)))

    def test_backup_identity_and_trace(self):
        s, row = self.state, self.row
        self.assertTrue(any(t[1] == [188,99,2325,3817] and t[3] == POLITICAL_REPLY
                            for t in row["trials"]))
        verify_root(row, True, political=True)
        verify_tree(s, row, NoModel())
        checked = Counter()
        check_replies(s, row, checked, set())
        self.assertGreater(checked["verified_political_reply"], 0)
        self.assertEqual(checked["reply_political_reply"], checked["verified_political_reply"])
        uncached = probe(s, "political_uncached")
        def decisions(r):
            return {k: v for k, v in r.items() if k != "replies"}
        self.assertEqual(decisions(row), decisions(uncached))
        original = probe(s, "search")
        verify_root(original, True)
        self.assertNotIn("replies", original)
        self.assertEqual(original["L"], row["L"])
        with self.assertRaises(ValueError):
            verify_root(row, True)

    def test_corrupt_records_rejected(self):
        i = next(i for i, t in enumerate(self.row["trials"]) if t[3] == POLITICAL_REPLY)
        for slot, bad in ((0, 0), (1, 5), (2, "outside"), (3, 257), (7, i)):
            row = deepcopy(self.row)
            row["replies"][i][slot] = bad
            with self.assertRaises(ValueError):
                check_replies(self.state, row, Counter(), set())
        row = deepcopy(self.row)
        row["trials"][i][1][-1] = 3822
        with self.assertRaises(ValueError):
            check_replies(self.state, row, Counter(), set())
        row = deepcopy(self.row)
        row["trials"][i][4] = 1
        with self.assertRaises(ValueError):
            verify_root(row, True, political=True)

    def test_domains_and_rule_policies(self):
        roots = pilot(0, 64) + sum((speed_deals(i) for i in (-1, 0, 1, 2)), [])
        self.assertEqual(roots, pilot(0, 1728))
        self.assertEqual(len(set(deals())), 2048)
        self.assertLess(max(roots), min(deals()))
        self.assertEqual(len(identity()["bots"]), 2)
        for opponent in ("greedy", "one_step"):
            s = self.state
            batch = _ladder.SearchBatch([s], [4], [0], "bare", opponent, 1, True, False)
            self.assertIsNone(batch.step(None))
            row = json.loads(batch.finish()[0][0])["rows"][0]
            self.assertEqual(row["kind"], opponent)
            self.assertEqual(row["action"], pyspiel.load_bot("duel_"+opponent, s.get_game(), 1).step(s))

    def test_real_root_drives_replies_but_not_the_answer(self):
        s = self.state
        q = dict(answers(s), seat=1)
        self.assertEqual(signature(self.row), signature(probe(s, "search")))
        item, risks = measure(self.row, q, AnswerCheck(s, q))
        self.assertTrue(risks[188]["candidate"])
        self.assertEqual(risks[188]["found"], risks[188]["visits"])
        self.assertEqual(risks[188]["q"], -1)
        after, path = continue_defense(s, q, (), item, 97)
        self.assertIsNone(continue_defense(after, q, path, item, 3821))
        self.assertEqual(item["complete_F"], 1)

    def test_clustered_bootstrap_and_stop_rules(self):
        self.assertIsNone(clustered_interval([1,1], [.2,.4]))
        self.assertEqual(clustered_interval([1,1,2],[.5,-.5,.1]), [0.,.1])
        def record(seed, mode, old, new):
            def fields(score):
                return dict(target_F=score, target_H=1-score, played_H=.2,
                            played_F=.1, complete_F=0., missed_F=0.)
            return dict(seed=seed, mode=mode, repeats=REPEATS, prior_F=.5,
                        search=fields(old), political=fields(new))
        records = [record(1,"greedy",.3,.6), record(2,"one_step",.4,.6)]
        self.assertTrue(gate(records)["passed"])
        one_source = [dict(r, mode="one_step") for r in records]
        self.assertFalse(gate(one_source)["passed"])
        self.assertEqual(gate([dict(r,seed=1) for r in records])["primary"], "inconclusive")
        self.assertFalse(gate(records[:1])["passed"])
        self.assertFalse(gate([])["passed"])
        records[1]["prior_F"] = .9
        self.assertFalse(gate(records)["passed"])
        records[1]["prior_F"] = .5
        records[0]["political"]["played_H"] += .01
        self.assertFalse(gate(records)["passed"])
        records[0]["repeats"] -= 1
        with self.assertRaises(ValueError):
            gate(records)

    def test_no_evaluation_after_an_inconclusive_result(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            complete(folder / "verify", verified=True)
            complete(folder / "speed", measured=True)
            complete(folder / "speed/audit", passed=True)
            complete(folder / "source", locked=True)
            complete(folder / "probe", passed=False)
            with self.assertRaisesRegex(ValueError, "missing passed evidence"):
                admission(folder)
            self.assertFalse((folder / "matches").exists())
