import ast
import csv
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.demo.episode_metadata import checkpoint_fingerprint
from experiments.demo.run_records import ReplayChunkWriter, EpisodeJournal, load_evaluation_plan
from experiments.demo.two_frame_replay import TwoFrameReplay
from serl_launcher.utils.policy_diagnostics import ActionDiagnostics
from summarize_robot_eval import summarize, write_review_template


class RunRecordsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_repeated_flush_does_not_overwrite_or_duplicate(self):
        writer = ReplayChunkWriter(self.root)
        online, human = [{"id": 1}], [{"id": 1}]
        self.assertEqual(writer.flush(130, online, human), {"buffer": 1, "demo_buffer": 1})
        self.assertEqual(writer.flush(130, online, human), {})
        online.append({"id": 2})
        writer.flush(130, online, human)
        chunks = sorted((self.root / "buffer").glob("*.pkl"))
        self.assertEqual([p.name for p in chunks], ["transitions_130.pkl", "transitions_131.pkl"])
        self.assertEqual([pickle.loads(p.read_bytes()) for p in chunks], [[{"id": 1}], [{"id": 2}]])

    def test_failed_publish_keeps_rows_and_cleans_temporary(self):
        online = [{"id": 1}]
        writer = ReplayChunkWriter(self.root)
        with patch("experiments.demo.run_records.os.link", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                writer.flush(2, online, [])
        self.assertEqual(online, [{"id": 1}])
        self.assertEqual(list((self.root / "buffer").iterdir()), [])
        writer.flush(2, online, [])
        self.assertEqual(online, [])

    def test_partial_stream_failure_retry_does_not_duplicate_online(self):
        writer = ReplayChunkWriter(self.root)
        online, human = [{"id": 1}], [lambda: None]
        with self.assertRaises((AttributeError, pickle.PicklingError)):
            writer.flush(3, online, human)
        self.assertFalse(online)
        self.assertEqual(len(human), 1)
        human[:] = [{"id": 1}]
        writer.flush(3, online, human)
        self.assertEqual(len(list((self.root / "buffer").glob("*.pkl"))), 1)

    def test_no_path_does_not_discard_data(self):
        rows = [1]
        self.assertEqual(ReplayChunkWriter(None).flush(0, rows, []), {})
        self.assertEqual(rows, [1])

    def test_evaluation_review_separates_assistance_unknown_and_success(self):
        journal = EpisodeJournal(self.root, {"mode": "evaluation", "checkpoint": "checkpoint_51000"})
        journal.write("evaluation_plan", trials=[{"trial_id": str(i)} for i in range(4)])
        for i, success, intervention in ((0, True, 0), (1, False, 0), (2, True, 5)):
            journal.episode({"bootstrap_mask": 0., "termination_reason": "local_horizon_reached" if i == 1 else "classifier_success"},
                            trial_id=str(i), layout_id="center", recorded_success=success,
                            intervention_steps=intervention, valid_steps=80, elapsed_s=9.)
        journal.close()
        result = summarize(journal.path)
        self.assertEqual(result["completed_trials"], 3)
        self.assertEqual(result["incomplete_trials"], 1)
        self.assertEqual(result["assisted_trials"], 1)
        self.assertEqual(result["recorded_autonomous_success_rate"], 1/3)
        self.assertEqual(result["recorded_success_rate_in_unassisted_subset"], .5)
        self.assertIsNone(result["human_reviewed_autonomous_success_rate"])
        review = self.root / "review.csv"
        write_review_template(journal.path, review)
        with self.assertRaises(FileExistsError):
            write_review_template(journal.path, review)
        with review.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run_id", "trial_id", "human_success"])
            writer.writerows([[journal.run_id, "0", "0"], [journal.run_id, "1", "1"]])
        result = summarize(journal.path, review)
        self.assertTrue(result["human_review_complete"])
        self.assertEqual(result["human_success_mean_steps"], 80)

    def test_plan_requires_distinct_trials_and_matching_count(self):
        plan = self.root / "plan.json"
        trial = {"trial_id": "L1", "layout_id": "left", "placement": "Place on L marker"}
        plan.write_text(json.dumps({"trials": [trial]}))
        self.assertEqual(load_evaluation_plan(plan, 0), [trial])
        with self.assertRaises(ValueError):
            load_evaluation_plan(plan, 2)
        plan.write_text(json.dumps({"trials": [trial, trial]}))
        with self.assertRaises(ValueError):
            load_evaluation_plan(plan, 0)

    def test_checkpoint_fingerprint_detects_content_changes(self):
        path = self.root / "checkpoint_250"
        path.write_bytes(b"old")
        old = checkpoint_fingerprint(path)
        path.write_bytes(b"new")
        self.assertNotEqual(old, checkpoint_fingerprint(path))

    def test_gripper_q_diagnostics_use_the_same_decision_and_command(self):
        log = ActionDiagnostics(self.root)
        stats = log.write(step=5, policy_version="v2",
                          distribution={"mu": np.zeros(6), "sigma": np.ones(6), "mode": np.zeros(6),
                                        "grasp_q_values": np.array([.2, .6, .3])},
                          sampled_action=np.zeros(7), submitted_action=None, executed_action=np.zeros(7),
                          context={"command_id": "c5", "request_id": "r3", "gripper_commanded_target": 1})
        log.close()
        row = json.loads(log.path.read_text())
        self.assertEqual(row["grasp_q_argmax_action"], 0)
        self.assertAlmostEqual(stats["grasp_q_top_gap"], .3)
        self.assertEqual(row["command_id"], "c5")
        self.assertEqual(row["gripper_commanded_target"], 1)

    def test_two_frame_truncation_bootstraps_without_crossing_reset(self):
        def row(i, end=False):
            return {"observations": i, "actions": i, "next_observations": i+1, "rewards": 0.,
                    "masks": 1., "dones": end, "infos": {
                        "session_id": "a", "action_step": i, "next_action_step": i+1,
                        "termination_reason": "operator_stop" if end else None}}
        replay = TwoFrameReplay(.99)
        replay.push(row(0))
        result = replay.push(row(1, True))
        self.assertTrue(result["dones"])
        self.assertEqual(result["masks"], .99)
        self.assertEqual(result["infos"]["termination_reason"], "operator_stop")
        self.assertIsNone(replay.push(row(2)))

    def test_actor_saves_before_reset_and_has_exit_flush(self):
        # Inspect integration without importing train_rlpd (which initializes JAX).
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "examples/train_rlpd.py").read_text())
        actor = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "actor")
        ending = next(n for n in ast.walk(actor) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "done or truncated")
        self.assertEqual(ast.unparse(ending.body[0]), "chunk_writer.flush(step, transitions, demo_transitions)")
        cleanup = next(n for n in actor.body if isinstance(n, ast.Try) and n.finalbody
                       and "held_writer.flush_pending()" in "\n".join(ast.unparse(x) for x in n.finalbody))
        self.assertIn("chunk_writer.flush", "\n".join(ast.unparse(x) for x in cleanup.finalbody))


if __name__ == "__main__":
    unittest.main()
