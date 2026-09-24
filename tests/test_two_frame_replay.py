import unittest

import gymnasium as gym
import numpy as np

from experiments.demo.two_frame_replay import TwoFrameReplay
from serl_launcher.data.explicit_next_image_replay_buffer import ExplicitNextImageReplayBuffer


def row(step, *, session="s", human=False, reward=0, done=False, valid=True):
    return {
        "observations": {"state": np.array([step], np.float32)},
        "actions": np.array([step + (100 if human else 0)], np.float32),
        "next_observations": {"state": np.array([step + 1], np.float32)},
        "rewards": reward,
        "masks": float(not done),
        "dones": done,
        "infos": {"session_id": session, "action_step": step,
                  "next_action_step": step + 1, "transition_valid": valid,
                  "hil_action_valid": human, "grasp_penalty": float(step) / 10},
    }


class TwoFrameReplayTest(unittest.TestCase):
    def test_hil_and_policy_keep_original_command_and_second_observation(self):
        aligner = TwoFrameReplay(0.9)
        self.assertIsNone(aligner.push(row(0, human=True, reward=1)))
        first = aligner.push(row(1, human=False, reward=2))
        np.testing.assert_array_equal(first["observations"]["state"], [0])
        np.testing.assert_array_equal(first["actions"], [100])
        np.testing.assert_array_equal(first["next_observations"]["state"], [2])
        self.assertEqual(first["rewards"], 2.8)
        self.assertEqual(first["masks"], 0.9)
        self.assertAlmostEqual(first["grasp_penalty"], 0.09)
        self.assertTrue(first["infos"]["hil_action_valid"])
        self.assertEqual(first["infos"]["replay_observation_delay_steps"], 2)
        self.assertEqual(first["infos"]["replay_next_action_step"], 2)
        second = aligner.push(row(2, human=True, reward=3, done=True))
        np.testing.assert_array_equal(second["observations"]["state"], [1])
        np.testing.assert_array_equal(second["actions"], [1])
        np.testing.assert_array_equal(second["next_observations"]["state"], [3])
        self.assertEqual(second["rewards"], 4.7)
        self.assertEqual(second["masks"], 0)
        self.assertTrue(second["dones"])
        self.assertFalse(second["infos"]["hil_action_valid"])
        self.assertIsNone(aligner.push(row(3)))

    def test_gap_invalid_row_and_session_change_drop_pending(self):
        aligner = TwoFrameReplay(0.99)
        self.assertIsNone(aligner.push(row(0)))
        self.assertIsNone(aligner.push(row(1, valid=False)))
        self.assertIsNone(aligner.push(row(2)))
        self.assertIsNone(aligner.push(row(3, session="new")))
        self.assertIsNone(aligner.push(row(5, session="new")))
        self.assertIsNotNone(aligner.push(row(6, session="new")))

    def test_zero_bootstrap_mask_ends_pairing_even_without_done_flag(self):
        aligner = TwoFrameReplay(0.99)
        first = row(0)
        first["masks"] = 0.0
        self.assertIsNone(aligner.push(first))
        self.assertIsNone(aligner.push(row(1)))


class ExplicitNextImageReplayTest(unittest.TestCase):
    def test_sparse_two_frame_images_sample_exact_endpoints(self):
        space = gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
            "image": gym.spaces.Box(0, 255, shape=(1, 2, 2, 3), dtype=np.uint8),
        })
        buffer = ExplicitNextImageReplayBuffer(
            space, gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
            capacity=2, image_keys=["image"],
        )
        def transition(start, end):
            return {"observations": {"state": np.array([start], np.float32),
                                      "image": np.full((1, 2, 2, 3), start, np.uint8)},
                    "actions": np.array([0], np.float32),
                    "next_observations": {"state": np.array([end], np.float32),
                                          "image": np.full((1, 2, 2, 3), end, np.uint8)},
                    "rewards": 0, "masks": 1, "dones": False}
        buffer.insert(transition(0, 2))
        buffer.insert(transition(5, 7))  # sparse HIL steps, no adjacent image assumption
        sample = buffer.sample(2, indx=np.array([0, 1]))
        np.testing.assert_array_equal(sample["observations"]["image"][:, 0, 0, 0, 0], [0, 5])
        np.testing.assert_array_equal(sample["next_observations"]["image"][:, 0, 0, 0, 0], [2, 7])
        buffer.insert(transition(8, 10))  # wrap and release old image references
        sample = buffer.sample(2, indx=np.array([0, 1]))
        np.testing.assert_array_equal(sample["observations"]["image"][:, 0, 0, 0, 0], [8, 5])
        np.testing.assert_array_equal(sample["next_observations"]["image"][:, 0, 0, 0, 0], [10, 7])
        with self.assertRaisesRegex(ValueError, "adjacent-frame"):
            buffer.sample(1, pack_obs_and_next_obs=True)


if __name__ == "__main__":
    unittest.main()
