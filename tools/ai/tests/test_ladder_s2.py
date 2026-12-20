import gzip
import hashlib
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import pyspiel
import torch

from tools.ai.ladder.evaluation import (
    BOTS, BOT_HASHES, DOMAIN, FIRST_ROOT, ROOTS, evaluate, summarize,
)
from tools.ai.ladder.opponents import tuned_opponent
from tools.ai.ladder.progress import (
    Milestone, assess, paired_gates, progress_rows, s1_milestone, s2_review, save_actor,
)
from tools.ai.ladder import DEFAULT_RUN, S2_RUN
from tools.ai.ladder.s3a import FROZEN_BOT_HASHES
from tools.ai.ladder.selfplay import Lane
from tools.ai.ladder.train import Schedule, checkpoint, initialize, main, restore


class S2Test(unittest.TestCase):
    def test_serial_worker_reuses_searches_across_seats_and_greedy_weights(self):
        game = pyspiel.load_game("seven_wonders_duel")
        bots = [
            (pyspiel.load_bot("duel_greedy", game, seat),
             pyspiel.load_bot("duel_tuned_greedy", game, seat,
                              {"token": tuned_opponent("s1").token}))
            for seat in (0, 1)
        ]

        def choose(serial, reverse):
            lane = Lane(game, 2026123010730)
            decisions = []
            with patch.dict(os.environ, DUEL_BOT_SERIAL=serial):
                while lane.advance():
                    seat = lane.state.current_player()
                    pair = bots[seat]
                    if reverse:
                        pair = pair[::-1]
                    moves = tuple(bot.step(lane.state) for bot in pair)
                    greedy, tuned = moves[::-1] if reverse else moves
                    decisions.append((seat, greedy, tuned))
                    lane.state.apply_action(greedy if seat == 0 else tuned)
            return decisions

        expected = choose("0", False)
        self.assertEqual({seat for seat, a, b in expected if a != b}, {0, 1})
        self.assertEqual(choose("1", False), expected)
        self.assertEqual(choose("1", True), expected)

    def test_s2_uses_a_separate_directory_and_supports_a_reduced_worker_count(self):
        base = Milestone("s1.ts", 192, 491520, 41139100, 856 / 1528)
        with patch("tools.ai.ladder.train.s1_milestone", return_value=base), patch(
            "tools.ai.ladder.train.train"
        ) as train:
            for stage, directory, workers, options in (
                ("S2", S2_RUN, 18, []), ("S2", S2_RUN, 14, ["--jobs", "14"]),
                ("S1", DEFAULT_RUN, 18, []),
            ):
                with patch("sys.argv", ["train", "--stage", stage, *options]):
                    main()
                path, _, _, jobs, schedule = train.call_args.args
                self.assertEqual((path, jobs), (directory, workers))
                self.assertEqual(schedule.s1, base if stage == "S2" else None)

    def test_only_the_verified_milestone_and_fixed_development_rows_can_seed_s2(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            board = root / "board.jsonl"
            actor = root / "actor-00192.ts"
            actor.write_bytes(b"test actor")
            digest = hashlib.sha256(actor.read_bytes()).hexdigest()
            (root / "updates.jsonl").write_text(json.dumps(dict(
                update=192, train_games=491520, train_decisions=41139100,
            )))
            rows = []
            for opponent, wdl in (("Random", [1526, 0, 2]), ("Greedy", [855, 2, 671]),
                                  ("OneStep", [651, 0, 877])):
                score = (wdl[0] + wdl[1] / 2) / (2 * ROOTS)
                rows.append(dict(stage="S1", update=192, train_games=491520, run=root.name,
                                 candidate=str(actor), opponent=opponent, wdl=wdl,
                                 opponent_bot_hash=BOT_HASHES[opponent], games=2 * ROOTS,
                                 roots=ROOTS, domain=DOMAIN, first_root=FIRST_ROOT,
                                 score=score, ci95=[score - 0.01, min(1, score + 0.01)],
                                 seat_scores=[score, score]))
            board.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "verified S1"):
                s1_milestone(root, board)
            with patch("tools.ai.ladder.progress.S1_ACTOR_SHA256", digest):
                expected = Milestone(str(actor), 192, 491520, 41139100, 856 / 1528)
                self.assertEqual(s1_milestone(root, board), expected)
                archived = [dict(r, opponent_bot_hash=FROZEN_BOT_HASHES[r["opponent"]])
                            for r in rows]
                board.write_text("\n".join(map(json.dumps, archived)))
                with self.assertRaisesRegex(ValueError, "evaluation record"):
                    s1_milestone(root, board)
                self.assertEqual(s1_milestone(root, board, bot_hashes=FROZEN_BOT_HASHES),
                                 expected)
                for edit in ({"score": 0.5602}, {"domain": "other"}, {"first_root": 17},
                             {"ci95": [0.57, 0.60]}, {"seat_scores": [0.55, 0.61]},
                             {"candidate": "another.ts"}, {"opponent_bot_hash": "changed"}):
                    board.write_text("\n".join(map(json.dumps, [rows[0], {**rows[1], **edit}, rows[2]])))
                    with self.assertRaisesRegex(ValueError, "evaluation record"):
                        s1_milestone(root, board)

    def test_review_counts_the_s1_games_and_only_triggers_stop_loss_below_45_percent(self):
        base = Milestone("s1.ts", 192, 491520, 41139100, 856 / 1528)
        with patch("tools.ai.ladder.train.s1_milestone", return_value=base):
            schedule = Schedule.for_s2(None)
        self.assertEqual(schedule.horizon, 10_000_000)
        self.assertEqual(schedule.tuned, tuned_opponent("s1"))
        done = base.train_games
        while done < schedule.horizon:
            games, one_step = schedule.next_batch(done)
            self.assertEqual(games % 8, 0)
            self.assertEqual(one_step % 2, 0)
            done += games
        self.assertEqual((done, games, one_step), (10_000_000, 640, 2))
        gates = {"one_step_lower": False}
        self.assertEqual(s2_review(done - games, 0.44, gates), "continue")
        self.assertEqual(s2_review(done, 0.44999, gates), "stop_loss")
        self.assertEqual(s2_review(done, 0.45, gates), "review_curve")
        self.assertEqual(s2_review(done, 0.55, {"one_step_lower": True}), "review_terminals")

    def test_step_size_changes_only_after_the_third_s2_evaluation_and_keeps_the_floor(self):
        base = Milestone("s1.ts", 192, 491520, 41139100, 856 / 1528)
        with patch("tools.ai.ladder.train.s1_milestone", return_value=base):
            new = Schedule.for_s2(None)
        old = Schedule()
        for update in range(192, 384):
            games = update * new.games_per_update
            self.assertEqual(new.rate(games), old.rate(games))
        self.assertEqual(new.rate(983040), old.rate(983040) / 2)
        self.assertEqual(new.rate(1_500_000), old.rate(1_500_000) / 2)
        self.assertEqual(new.rate(1_800_000), old.rate(2_000_000))
        self.assertEqual(new.rate(10_000_000), old.rate(2_000_000))

    def test_gates_use_the_unrounded_milestone_and_both_onestep_seats(self):
        floor = 856 / 1528
        rows = [dict(opponent=name, roots=ROOTS, run="test", update=256,
                     train_games=655360, candidate="candidate.ts", score=score,
                     ci95=[0.501, 0.6], seat_scores=[0.50, 0.58])
                for name, score in zip(BOTS, (0.95, floor, 0.54), strict=True)]
        self.assertTrue(all(paired_gates(rows, greedy_floor=floor).values()))
        for i, change, name in (
            (0, {"score": 0.9499}, "random"),
            (1, {"score": 0.5602}, "greedy_retained"),
            (2, {"ci95": [0.5, 0.58]}, "one_step_lower"),
            (2, {"seat_scores": [0.49, 0.6]}, "one_step_seats"),
        ):
            altered = rows.copy()
            altered[i] = {**rows[i], **change}
            gates = paired_gates(altered, greedy_floor=floor)
            self.assertEqual([k for k in gates if not gates[k]], [name])

    def test_s1_adam_history_and_counters_continue_in_a_separate_directory(self):
        old = Schedule()
        model, opt = initialize(old, "cpu")
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "s2"
            out.mkdir()
            actor = root / "actor-00016.ts"
            save_actor(model, actor)
            checkpoint(root, old, model, opt, {"update": 0})
            row = {"update": 16, "train_games": 40960, "train_decisions": 123}
            checkpoint(root, old, model, opt, row)
            base = Milestone(str(actor), 16, 40960, 123, 0.56)
            new = replace(old, s1=base, tuned=tuned_opponent("s1"), horizon=10_000_000)
            self.assertEqual(old.rate(40960), new.rate(40960))
            clone, adam = initialize(new, "cpu")
            start, history = restore(out, new, clone, adam)
            self.assertEqual(start, row)
            self.assertEqual(sorted(history), [0, 16])
            self.assertFalse(list(out.iterdir()))
            self.assertFalse((root / "updates.jsonl").exists())
            self.assertEqual(len(opt.state), len(adam.state))
            for p, q in zip(model.parameters(), clone.parameters(), strict=True):
                self.assertTrue(torch.equal(p, q))
                for name, v in opt.state[p].items():
                    self.assertTrue(torch.equal(v, adam.state[q][name]))
            with self.assertRaisesRegex(ValueError, "overwrite"):
                restore(root, new, clone, adam)
            with self.assertRaisesRegex(ValueError, "milestone"):
                restore(out, replace(new, s1=replace(base, train_games=0)), clone, adam)
            checkpoint(out, new, clone, adam, {**row, "update": 17})
            with patch("builtins.print"):
                for _ in range(2):
                    resumed, _ = restore(out, new, clone, adam)
                    self.assertEqual(resumed["update"], 17)
            self.assertEqual(json.loads((out / "updates.jsonl").read_text())["update"], 17)
            with self.assertRaisesRegex(ValueError, "schedule"):
                restore(out, old, clone, adam)

    @unittest.skipUnless(os.environ.get("DUEL_AI_RUNNER"), "requires built runner")
    def test_saved_pairs_reproduce_the_real_runner_score_and_interval(self):
        model, _ = initialize(Schedule(), "cpu")
        with TemporaryDirectory() as tmp:
            actor = Path(tmp) / "actor.ts"
            save_actor(model, actor)
            path = Path(tmp) / "evaluations" / "games.jsonl.gz"
            row = evaluate(os.environ["DUEL_AI_RUNNER"], actor, "Random", 2,
                           roots=3, games_path=path)
            with gzip.open(row["games_path"], "rt") as stream:
                games = [json.loads(line) for line in stream]
            self.assertTrue(all(g["transcript"] for g in games))
            self.assertEqual(len(games), 6)
            for key, value in summarize(games, 3).items():
                self.assertEqual(row[key], value)

            serial = Path(tmp) / "serial.jsonl.gz"
            evaluate(os.environ["DUEL_AI_RUNNER"], actor, "Random", 1,
                     roots=3, games_path=serial)
            with gzip.open(serial, "rt") as stream:
                reference = [json.loads(line) for line in stream]
            for actual, expected in zip(games, reference, strict=True):
                self.assertEqual(
                    {k: v for k, v in actual.items() if not k.endswith("_ns")},
                    {k: v for k, v in expected.items() if not k.endswith("_ns")},
                )

    def test_s2_records_milestone_separately_from_rolling_reference(self):
        model, _ = initialize(Schedule(), "cpu")
        tuned = tuned_opponent("s1")
        base = Milestone("s1.ts", 192, 491520, 41139100, 856 / 1528)

        def fake(runner, candidate, opponent, jobs, *, games_path):
            wins = 1512 if opponent == "Random" else 870
            score = wins / (2 * ROOTS)
            return dict(candidate=str(candidate), opponent=str(opponent), roots=ROOTS,
                        domain=DOMAIN, first_root=FIRST_ROOT, games=2 * ROOTS,
                        opponent_bot_hash=getattr(opponent, "policy_hash", BOT_HASHES.get(opponent)),
                        wdl=[wins, 0, 2 * ROOTS - wins], score=score,
                        ci95=[score - 0.01, score + 0.01], seat_scores=[score, score])

        with TemporaryDirectory() as tmp, patch("builtins.print"), patch(
            "tools.ai.ladder.progress.evaluate", side_effect=fake
        ) as measure:
            root = Path(tmp)
            board = root / "scoreboard.jsonl"
            for step in (256, 320, 320):
                result = assess(model, root, board, "runner", 2, step, step * 2560,
                                s1=base, tuned=tuned)
                self.assertTrue(all(result.values()))
            self.assertEqual(measure.call_count, 11)
            paths = [c.kwargs["games_path"].name for c in measure.call_args_list]
            self.assertEqual(len(set(paths)), 11)
            self.assertIn("00320-S1.jsonl.gz", paths)
            self.assertIn("00320-Previous.jsonl.gz", paths)
            self.assertIn("00320-OneStep.jsonl.gz", paths)
            self.assertEqual(progress_rows(board, root.name), [])
            rows = progress_rows(board, root.name, "S2")
            with self.assertRaisesRegex(ValueError, "missing S1 Greedy floor"):
                paired_gates(rows[:5])
            self.assertEqual([r["update"] for r in rows if r.get("milestone")], [256, 320])
            self.assertEqual([r["opponent"] for r in rows if r.get("rolling")],
                             [str(root / "actor-00256.ts")])
            ElementTree.parse(root / "scores.svg")
            self.assertIn("S2 ·", (root / "scores.svg").read_text())
            for change in ({"domain": "other"}, {"first_root": FIRST_ROOT + 1},
                           {"opponent_bot_hash": "other"}, {"seat_scores": [0.1, 0.1]}):
                damaged = [{**r, **change} if r["update"] == 320 and r["opponent"] == "OneStep"
                           else r for r in rows]
                board.write_text("\n".join(map(json.dumps, damaged)))
                with self.assertRaisesRegex(ValueError, "invalid S2 evaluation record"):
                    assess(model, root, board, "runner", 2, 320, 320 * 2560,
                           s1=base, tuned=tuned)
            self.assertEqual(measure.call_count, 11)
