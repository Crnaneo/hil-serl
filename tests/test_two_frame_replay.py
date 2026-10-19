import unittest

import gymnasium as gym
import numpy as np

from experiments.demo.two_frame_replay import TwoFrameReplay
from serl_launcher.data.data_store import ExplicitNextImageReplayBufferDataStore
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


def image_spaces(keys=("image",), shape=(1, 2, 2, 3)):
    space = gym.spaces.Dict({
        "state": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
        **{key: gym.spaces.Box(0, 255, shape=shape, dtype=np.uint8) for key in keys},
    })
    return space, gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)


def image_buffer(capacity, keys=("image",), shape=(1, 2, 2, 3), **kwargs):
    return ExplicitNextImageReplayBuffer(
        *image_spaces(keys, shape), capacity=capacity, image_keys=list(keys), **kwargs,
    )


def image_row(start, end, obs_images, next_images):
    return {"observations": {"state": np.array([start], np.float32), **obs_images},
            "actions": np.array([0], np.float32),
            "next_observations": {"state": np.array([end], np.float32), **next_images},
            "rewards": 0, "masks": 1, "dones": False}


class ExplicitNextImageReplayTest(unittest.TestCase):
    def test_sparse_two_frame_images_sample_exact_endpoints(self):
        buffer = image_buffer(capacity=2)
        def transition(start, end):
            return image_row(start, end, {"image": np.full((1, 2, 2, 3), start, np.uint8)},
                             {"image": np.full((1, 2, 2, 3), end, np.uint8)})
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

    def test_random_rows_sample_exact_frames_across_chunks_and_wraps(self):
        rng = np.random.default_rng(0)
        shape, capacity, keys = (1, 4, 4, 3), 32, ("a", "b")
        # Five frames per chunk forces many chunks; a small palette forces sharing.
        buffer = image_buffer(capacity, keys, shape, frame_chunk_bytes=5 * int(np.prod(shape)))
        palette = rng.integers(0, 256, (12,) + shape, dtype=np.uint8)
        expected, previous = {}, None
        for step in range(200):
            frames = {}
            for key in keys:
                # Usually reuse the previous next frame, as consecutive online rows do.
                obs = (previous[key][1] if previous is not None and rng.random() < .7
                       else palette[rng.integers(len(palette))])
                nxt = (palette[rng.integers(len(palette))] if rng.random() < .5
                       else rng.integers(0, 256, shape, dtype=np.uint8))
                frames[key] = (obs, nxt)
            buffer.insert(image_row(step, step + 1, {k: v[0] for k, v in frames.items()},
                                    {k: v[1] for k, v in frames.items()}))
            expected[step % capacity], previous = frames, frames
        indx = rng.integers(0, capacity, 64)
        sample = buffer.sample(64, indx=indx)
        for key in keys:
            np.testing.assert_array_equal(sample["observations"][key], np.stack([expected[i][key][0] for i in indx]))
            np.testing.assert_array_equal(sample["next_observations"][key], np.stack([expected[i][key][1] for i in indx]))
            table = buffer._tables[key]
            live = {expected[i][key][j].tobytes() for i in range(capacity) for j in (0, 1)}
            self.assertEqual(len(table), len(live))  # overwritten rows drop their references
            self.assertLessEqual(table.allocated_slots, 2 * capacity + 2)  # freed slots are reused
            self.assertGreater(len(table._chunks), 1)
        sample["observations"]["a"][...] = 0  # a sample is a copy, never a view of the table
        np.testing.assert_array_equal(buffer.sample(64, indx=indx)["observations"]["a"],
                                      np.stack([expected[i]["a"][0] for i in indx]))

    def test_failed_insert_releases_its_new_frames(self):
        buffer = image_buffer(capacity=2)
        buffer.insert(image_row(0, 2, {"image": np.full((1, 2, 2, 3), 0, np.uint8)},
                                {"image": np.full((1, 2, 2, 3), 2, np.uint8)}))
        bad = image_row(3, 4, {"image": np.full((1, 2, 2, 3), 3, np.uint8)},
                        {"image": np.full((1, 2, 2, 3), 4, np.uint8)})
        del bad["actions"]
        with self.assertRaises(KeyError):
            buffer.insert(bad)
        self.assertEqual(len(buffer), 1)
        self.assertEqual(len(buffer._tables["image"]), 2)
        with self.assertRaisesRegex(ValueError, "expected uint8"):
            buffer.insert(image_row(5, 6, {"image": np.full((1, 2, 2, 3), 5, np.uint8)},
                                    {"image": np.zeros((1, 2, 2, 3), np.float32)}))
        self.assertEqual(len(buffer._tables["image"]), 2)

    def test_data_store_insert_count_keeps_growing_past_capacity(self):
        # The learner throttle budgets gradient steps from num_inserted; len()
        # saturates at capacity and would stall training once replay is full.
        store = ExplicitNextImageReplayBufferDataStore(*image_spaces(), capacity=2, image_keys=["image"])
        for step in range(5):
            store.insert(image_row(step, step + 1, {"image": np.full((1, 2, 2, 3), step, np.uint8)},
                                   {"image": np.full((1, 2, 2, 3), step + 1, np.uint8)}))
        self.assertEqual(len(store), 2)
        self.assertEqual(store.num_inserted, 5)
        bad = image_row(9, 9, {"image": np.zeros((1, 2, 2, 3), np.uint8)},
                        {"image": np.zeros((1, 2, 2, 3), np.uint8)})
        del bad["actions"]
        with self.assertRaises(KeyError):
            store.insert(bad)
        self.assertEqual(store.num_inserted, 5)  # failed inserts are not counted


if __name__ == "__main__":
    unittest.main()
