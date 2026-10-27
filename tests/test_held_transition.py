import unittest

from experiments.demo.held_transition import HeldTransitionWriter


class HeldTransitionWriterTest(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.writer = HeldTransitionWriter(
            lambda obs, act, nxt, rew, done, info, to_intvn: self.rows.append((obs, rew, done, info, to_intvn)))

    def step(self, i, end=False, reward=0, info=None, intv=False):
        self.writer.valid(i, None, i + 1, reward, end, info or {"bootstrap_mask": 1.0}, intv)

    def test_rows_are_written_one_step_late_and_a_valid_end_flushes_both(self):
        self.step(0)
        self.assertEqual(self.rows, [])
        self.step(1)
        self.assertEqual([r[0] for r in self.rows], [0])
        self.step(2, end=True, reward=1, info={"bootstrap_mask": 0.0})
        self.assertEqual([(r[0], r[2]) for r in self.rows], [(0, False), (1, False), (2, True)])
        self.assertFalse(self.writer.empty_end(0, True, {}))  # Nothing held after a stored end.

    def test_f_on_an_empty_step_terminates_the_held_row(self):
        self.step(0)
        self.step(1, intv=True)
        self.assertTrue(self.writer.empty_end(0, True, {"mark": 1, "succeed": False,
                                                          "termination_reason": "mark_failure"}))
        obs, reward, done, info, intv = self.rows[-1]
        self.assertEqual((obs, reward, done, intv), (1, 0, True, True))
        self.assertEqual((info["bootstrap_mask"], info["mark"], info["termination_reason"]),
                         (0.0, 1, "mark_failure"))
        self.assertTrue(info["terminal_moved_from_empty_step"])

    def test_space_on_an_empty_step_keeps_the_success_reward(self):
        self.step(0)
        self.writer.empty_end(1, True, {"succeed": True, "termination_reason": "manual_reward"})
        obs, reward, done, info, _ = self.rows[-1]
        self.assertEqual((reward, done, info["bootstrap_mask"], info["succeed"]), (1, True, 0.0, True))

    def test_time_limit_on_an_empty_step_ends_without_stopping_bootstrap(self):
        self.step(0)
        self.writer.empty_end(0, False, {})
        self.assertEqual((self.rows[-1][2], self.rows[-1][3]["bootstrap_mask"]), (True, 1.0))

    def test_held_info_is_not_mutated(self):
        info = {"bootstrap_mask": 1.0}
        self.step(0, info=info)
        self.writer.empty_end(0, True, {"mark": 1})
        self.assertEqual(info, {"bootstrap_mask": 1.0})

    def test_stop_on_empty_step_keeps_original_observation_and_provenance(self):
        self.step(7, info={"bootstrap_mask": 1., "command_id": "executed-7"})
        self.writer.empty_end(0, False, {"termination_reason": "operator_stop", "operator_stop": 1,
                                       "terminated": False, "truncated": True, "episode_end": True,
                                       "episode_step": 8, "max_episode_length": 130})
        row = self.rows[-1]
        self.assertEqual(row[0], 7)
        self.assertTrue(row[2])
        self.assertEqual(row[3]["bootstrap_mask"], 1.)
        self.assertEqual(row[3]["command_id"], "executed-7")
        self.assertEqual(row[3]["termination_reason"], "operator_stop")
        self.assertTrue(row[3]["truncated"])

    def test_exit_flush_preserves_nonterminal_mask_and_is_idempotent(self):
        self.step(0, intv=True)
        self.assertTrue(self.writer.flush_pending())
        self.assertFalse(self.writer.flush_pending())
        _, reward, done, info, intv = self.rows[0]
        self.assertEqual((reward, done, info["bootstrap_mask"], intv), (0, False, 1., True))
        self.assertTrue(info["collection_segment_end"])


if __name__ == "__main__":
    unittest.main()
