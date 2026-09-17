import json
import queue
import socket
import threading
import time
import unittest

import gymnasium as gym
import numpy as np
import websockets.sync.client
from scipy.spatial.transform import Rotation

from experiments.demo.droid_env import (
    DroidLocalHorizonWrapper,
    DroidPolicyServerEnv,
    _PolicyRequest,
    pack_message,
    unpack_message,
)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _protocol_obs(
    session_id, pose, gripper, hil_mode, tcp_vel=None,
    hil_action=None, hil_action_valid=None,
):
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    obs = {
        "endpoint": "action",
        "session_id": session_id,
        "observation/exterior_image_0_left": image,
        "observation/exterior_image_1_left": image + 1,
        "observation/wrist_image_left": image + 2,
        "observation/cartesian_position": np.asarray(pose, dtype=np.float32),
        "observation/gripper_position": np.asarray([gripper], dtype=np.float32),
        "observation/force_torque": np.arange(6, dtype=np.float32),
        "observation/hil_mode_code": np.asarray([hil_mode], dtype=np.float32),
    }
    if tcp_vel is not None:
        obs["observation/tcp_vel"] = np.asarray(tcp_vel, dtype=np.float32)
    if hil_action is not None:
        obs["observation/hil_action"] = np.asarray(hil_action, dtype=np.float32)
    if hil_action_valid is not None:
        obs["observation/hil_action_valid"] = np.asarray([hil_action_valid], dtype=np.bool_)
    return obs


class _Config:
    POLICY_SERVER_URL = None
    IMAGE_SIZE = 32
    CAMERA_MAPPING = {
        "exterior_0": "observation/exterior_image_0_left",
        "exterior_1": "observation/exterior_image_1_left",
        "wrist": "observation/wrist_image_left",
    }
    CONTROL_HZ = 10.0
    MAX_EPISODE_LENGTH = 0
    HIL_SERL_TRANSLATION_DELTA_SCALE = 0.01
    HIL_SERL_ROTATION_DELTA_SCALE = 0.06
    DROID_TRANSLATION_DELTA_SCALE = 0.075
    DROID_ROTATION_DELTA_SCALE = 0.15
    GRIPPER_MOTION_DEADBAND = 0.01
    RELATIVE_POSE = True


class DroidPolicyServerEnvTest(unittest.TestCase):
    def test_metadata_is_json_serializable_after_msgpack_round_trip(self):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        metadata = unpack_message(pack_message(env._server_metadata()))
        decoded = json.loads(json.dumps(metadata, sort_keys=True))
        self.assertEqual(decoded, metadata)
        self.assertIsInstance(decoded["policy_to_droid_scale"], list)
        np.testing.assert_allclose(
            decoded["policy_to_droid_scale"],
            [0.01 / 0.075] * 3 + [0.06 / 0.15] * 3,
        )

    def test_msgpack_numpy_compatible_round_trip(self):
        source = {
            "image": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
            "state": np.asarray([1.25, -2.5], dtype=np.float32),
        }
        decoded = unpack_message(pack_message(source))
        np.testing.assert_array_equal(decoded["image"], source["image"])
        np.testing.assert_array_equal(decoded["state"], source["state"])

    def test_tcp_vel_missing_falls_back_to_zeros(self):
        # Old DROID backends omit both wire keys; the adapter must not raise
        # and must keep the placeholder at exact zeros.
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        obs = env._construct_obs(
            _protocol_obs("s", np.zeros(6), 0.5, 0)  # no tcp_vel key
        )
        np.testing.assert_array_equal(obs["state"]["tcp_vel"], np.zeros(6))

    def test_tcp_vel_rotates_base_to_ee_frame(self):
        # Wire velocity is base-frame [v (m/s), w (rad/s)]. The adapter must
        # rotate both components with the inverse of the current absolute EE
        # orientation, matching upstream HIL-SERL's RelativeFrame convention.
        pose = np.asarray([0.1, -0.2, 0.3, 0.2, -0.1, 0.4])
        vel_base = np.asarray([0.05, -0.03, 0.02, 0.1, -0.2, 0.15])
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        env._reset_pose = pose.copy()  # disable relative-pose shift for clarity
        obs = env._construct_obs(
            _protocol_obs("s", pose, 0.5, 0, tcp_vel=vel_base)
        )
        rotation = Rotation.from_euler("xyz", pose[3:])
        expected = np.concatenate(
            [
                rotation.inv().apply(vel_base[:3]),
                rotation.inv().apply(vel_base[3:]),
            ]
        ).astype(np.float32)
        np.testing.assert_allclose(obs["state"]["tcp_vel"], expected, atol=1e-6)

        # A velocity aligned with an EE-frame axis stays invariant in that
        # frame: pick v_base = R * x_hat, expect v_ee = [1, 0, 0] * |v|.
        pose_identity = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        v_base = np.asarray([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        env2 = DroidPolicyServerEnv(fake_env=True, config=_Config())
        env2._reset_pose = pose_identity.copy()
        obs2 = env2._construct_obs(
            _protocol_obs("s", pose_identity, 0.5, 0, tcp_vel=v_base)
        )
        np.testing.assert_allclose(
            obs2["state"]["tcp_vel"], [2.0, 0, 0, 0, 0, 0], atol=1e-6
        )

    def test_tcp_vel_invalid_shape_raises(self):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        bad_obs = _protocol_obs(
            "s", np.zeros(6), 0.5, 0, tcp_vel=np.zeros(3)
        )
        with self.assertRaises(ValueError):
            env._construct_obs(bad_obs)

    def _step_protocol(self, current, following):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        self.addCleanup(env.close)
        for obs in (current, following):
            env._events.put(_PolicyRequest(
                connection_id=1, session_id=obs["session_id"], observation=obs,
                response=queue.Queue(), received_at=time.perf_counter(),
            ))
        env.reset()
        return env.step(np.zeros(7, dtype=np.float32))

    def test_hil_label_uses_current_request_and_absolute_eef_frame(self):
        # No observed motion: the target residual still labels this transition.
        # The reset-relative pose is identity, but the absolute EEF is rotated.
        pose = [0.1, 0.2, 0.3, 0, 0, np.pi / 2]
        for prefix in ("", "observation/"):
            with self.subTest(prefix=prefix):
                current = _protocol_obs("s", pose, 0.5, 0)
                raw = np.array([0.004, 0.002, 0.001, 0.012, 0.024, 0.006], np.float32)
                current[prefix + "hil_action"] = raw
                current[prefix + "hil_action_valid"] = np.array([True])
                following = _protocol_obs(
                    "s", pose, 0.5, 0, hil_action=-raw, hil_action_valid=False,
                )
                obs, _, done, _, info = self._step_protocol(current, following)
                self.assertFalse(done)
                self.assertTrue(info["transition_valid"])
                self.assertTrue(info["hil_action_valid"])
                np.testing.assert_array_equal(info["hil_action"], raw)
                np.testing.assert_allclose(
                    info["intervene_action"], [0.2, -0.4, 0.1, 0.4, -0.2, 0.1, 0], atol=1e-6,
                )
                self.assertEqual(sum(value.size for value in obs["state"].values()), 19)
                self.assertNotIn("hil_action", obs)
                self.assertNotIn("hil_action", obs["state"])

    def test_policy_step_does_not_use_next_hil_label_or_legacy_mode(self):
        current = _protocol_obs(
            "s", np.zeros(6), 0.5, 1, hil_action=np.zeros(6), hil_action_valid=False,
        )
        following = _protocol_obs(
            "s", np.ones(6), 0.5, 1, hil_action=np.ones(6), hil_action_valid=True,
        )
        _, _, _, _, info = self._step_protocol(current, following)
        self.assertTrue(info["transition_valid"])
        self.assertFalse(info["hil_action_valid"])
        self.assertNotIn("intervene_action", info)

    def test_valid_zero_hil_action_and_gripper_motion(self):
        for gripper, expected in ((0.8, -1), (0.2, 1), (0.505, 0)):
            with self.subTest(gripper=gripper):
                current = _protocol_obs(
                    "s", np.zeros(6), 0.5, 0,
                    hil_action=np.zeros(6), hil_action_valid=True,
                )
                following = _protocol_obs("s", np.ones(6), gripper, 1)
                _, _, _, _, info = self._step_protocol(current, following)
                self.assertTrue(info["hil_action_valid"])
                np.testing.assert_array_equal(info["intervene_action"], [0] * 6 + [expected])

    def test_hil_component_and_group_limits_before_policy_clipping(self):
        # Large x components are clipped before group normalization; small y
        # components stay below the policy clip so a wrong order is observable.
        raw = np.array([0.15, 0.00375, 0, 0.3, 0.03, 0], np.float32)
        current = _protocol_obs(
            "s", np.zeros(6), 0.5, 0, hil_action=raw, hil_action_valid=True,
        )
        following = _protocol_obs("s", np.zeros(6), 0.5, 1)
        _, _, _, _, info = self._step_protocol(current, following)
        expected = [1, 0.375 / np.sqrt(1 + 0.05**2), 0,
                    1, 0.5 / np.sqrt(1 + 0.2**2), 0, 0]
        np.testing.assert_allclose(info["intervene_action"], expected, atol=1e-6)
        np.testing.assert_array_equal(info["hil_action"], raw)
        self.assertEqual(info["intervene_action"].dtype, np.float32)

    def test_missing_legacy_hil_label_skips_transition_without_pose_fallback(self):
        for next_mode in (0, 1):
            with self.subTest(next_mode=next_mode):
                current = _protocol_obs("s", np.zeros(6), 0.5, 1)
                following = _protocol_obs("s", np.ones(6), 0.9, next_mode)
                _, _, done, _, info = self._step_protocol(current, following)
                self.assertFalse(done)
                self.assertIsNone(info["hil_action_valid"])
                self.assertNotIn("hil_action", info)
                self.assertNotIn("intervene_action", info)
                self.assertEqual(info["transition_valid"], next_mode == 0)
                if next_mode:
                    self.assertEqual(info["transition_invalid_reason"], "missing_hil_action")

    def test_invalid_hil_labels_raise_before_reply(self):
        cases = (
            {"hil_action": np.zeros(6)},
            {"hil_action_valid": [False]},
            {"hil_action": np.zeros(7), "hil_action_valid": [True]},
            {"hil_action": [np.nan] * 6, "hil_action_valid": [True]},
            {"hil_action": [np.inf] * 6, "hil_action_valid": [False]},
            {"hil_action": np.zeros(6), "hil_action_valid": [True, False]},
            {"hil_action": np.zeros(6), "hil_action_valid": [np.nan]},
            {"hil_action": np.zeros(6), "hil_action_valid": [2]},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                env = DroidPolicyServerEnv(fake_env=True, config=_Config())
                self.addCleanup(env.close)
                obs = _protocol_obs("s", np.zeros(6), 0.5, 0)
                obs.update(fields)
                request = _PolicyRequest(1, "s", obs, queue.Queue(), time.perf_counter())
                env._events.put(request)
                env.reset()
                with self.assertRaises(ValueError):
                    env.step(np.zeros(7))
                self.assertTrue(request.response.empty())

    def test_session_boundary_discards_even_a_valid_hil_label(self):
        current = _protocol_obs(
            "s", np.zeros(6), 0.5, 0,
            hil_action=np.full(6, 0.001), hil_action_valid=True,
        )
        following = _protocol_obs("new-session", np.zeros(6), 0.5, 1)
        _, _, done, _, info = self._step_protocol(current, following)
        self.assertTrue(done)
        self.assertFalse(info["transition_valid"])
        self.assertNotIn("intervene_action", info)

    def test_missing_hil_label_does_not_block_the_next_policy_step(self):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        self.addCleanup(env.close)
        frames = (
            _protocol_obs("s", np.zeros(6), 0.5, 0),
            _protocol_obs("s", np.zeros(6), 0.5, 1,
                          hil_action=np.zeros(6), hil_action_valid=False),
            _protocol_obs("s", np.zeros(6), 0.5, 0,
                          hil_action=np.zeros(6), hil_action_valid=False),
        )
        for obs in frames:
            env._events.put(_PolicyRequest(1, "s", obs, queue.Queue(), time.perf_counter()))
        env.reset()
        _, _, _, _, missing_info = env.step(np.zeros(7))
        self.assertFalse(missing_info["transition_valid"])
        _, _, _, _, policy_info = env.step(np.zeros(7))
        self.assertTrue(policy_info["transition_valid"])
        self.assertFalse(policy_info["hil_action_valid"])
        self.assertNotIn("intervene_action", policy_info)

    def test_client_push_action_reply_and_same_step_hil_label(self):
        config = _Config()
        port = _free_port()
        config.POLICY_SERVER_URL = f"ws://127.0.0.1:{port}"
        env = DroidPolicyServerEnv(config=config)
        try:
            deadline = time.time() + 3.0
            while True:
                try:
                    ws = websockets.sync.client.connect(
                        f"ws://127.0.0.1:{port}",
                        compression=None,
                        max_size=None,
                        proxy=None,
                    )
                    break
                except OSError:
                    if time.time() >= deadline:
                        raise
                    time.sleep(0.02)

            with ws:
                metadata = unpack_message(ws.recv())
                self.assertEqual(json.loads(json.dumps(metadata, sort_keys=True)), metadata)
                self.assertEqual(metadata["action_shape"], [1, 7])
                self.assertEqual(metadata["image_resolution"], [32, 32])
                self.assertEqual(metadata["control_hz"], 10.0)
                self.assertEqual(metadata["control_period_ms"], 100.0)
                np.testing.assert_allclose(
                    metadata["policy_to_droid_scale"],
                    [0.01 / 0.075] * 3 + [0.06 / 0.15] * 3,
                )

                pose0 = np.asarray([0, 0, 0, 0, 0, np.pi / 2], dtype=np.float32)
                vel0 = np.asarray([0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                ws.send(pack_message(
                    _protocol_obs(
                        "episode-a", pose0, 0.2, 0, tcp_vel=vel0,
                        hil_action=[0.0025, 0.005, 0, 0, 0.03, 0],
                        hil_action_valid=True,
                    )
                ))
                obs0, info0 = env.reset()
                self.assertEqual(info0["session_id"], "episode-a")
                rotation0 = Rotation.from_euler("xyz", pose0[3:])
                np.testing.assert_allclose(
                    obs0["state"]["tcp_vel"],
                    np.concatenate([
                        rotation0.inv().apply(vel0[:3]),
                        rotation0.inv().apply(vel0[3:]),
                    ]).astype(np.float32),
                    atol=1e-6,
                )
                self.assertEqual(set(obs0["images"]), {"exterior_0", "exterior_1", "wrist"})

                result_holder = {}

                def step_once():
                    result_holder["value"] = env.step(
                        np.asarray([1, 0, 0, 1, 0, 0, -1], dtype=np.float32)
                    )

                thread = threading.Thread(target=step_once)
                thread.start()
                response = unpack_message(ws.recv())
                self.assertEqual(response["actions"].shape, (1, 7))
                np.testing.assert_allclose(
                    response["actions"][0, :6],
                    [0, 0.01 / 0.075, 0, 0, 0.06 / 0.15, 0],
                    atol=1e-6,
                )
                self.assertEqual(float(response["actions"][0, 6]), 1.0)

                base_translation_delta = np.asarray([0.005, 0.01, 0])
                previous_rotation = Rotation.from_euler("xyz", pose0[3:])
                base_rotation_delta = previous_rotation.apply([0.06, 0, 0])
                next_rotation = Rotation.from_euler(
                    "xyz", base_rotation_delta
                ) * previous_rotation
                pose1 = np.concatenate(
                    [base_translation_delta, next_rotation.as_euler("xyz")]
                ).astype(np.float32)
                ws.send(pack_message(_protocol_obs(
                    "episode-a", pose1, 0.8, 1,
                    hil_action=np.zeros(6), hil_action_valid=False,
                )))
                thread.join(timeout=3.0)
                self.assertFalse(thread.is_alive())
                obs1, _, done, _, info1 = result_holder["value"]
                self.assertFalse(done)
                self.assertEqual(info1["hil_mode_code"], 1)
                np.testing.assert_allclose(
                    obs1["state"]["tcp_pose"],
                    [0.01, -0.005, 0, 0.06, 0, 0],
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    info1["intervene_action"],
                    [0.5, -0.25, 0, 0.5, 0, 0, -1.0],
                    atol=1e-5,
                )

                terminal_holder = {}

                def terminal_step():
                    terminal_holder["value"] = env.step(np.zeros(7, dtype=np.float32))

                terminal_thread = threading.Thread(target=terminal_step)
                terminal_thread.start()
                terminal_response = unpack_message(ws.recv())
                self.assertEqual(terminal_response["actions"].shape, (1, 7))
                ws.close()
                terminal_thread.join(timeout=3.0)
                self.assertFalse(terminal_thread.is_alive())
                _, _, done, _, terminal_info = terminal_holder["value"]
                self.assertTrue(done)
                self.assertFalse(terminal_info["transition_valid"])
        finally:
            env.close()


class _CountingEnv(gym.Env):
    """Expose curr_path_length the way DroidPolicyServerEnv does."""

    def __init__(self, terminate_at=None):
        super().__init__()
        self.curr_path_length = 0
        self.terminate_at = terminate_at

    def step(self, action):
        self.curr_path_length += 1
        terminated = self.terminate_at == self.curr_path_length
        info = {"transition_valid": True}
        if terminated:
            info["termination_reason"] = "stub_session_ended"
        return np.zeros(1, dtype=np.float32), 0.0, terminated, False, info

    def reset(self, **kwargs):
        self.curr_path_length = 0
        return np.zeros(1, dtype=np.float32), {}


class DroidLocalHorizonWrapperTest(unittest.TestCase):
    def test_terminates_after_local_horizon(self):
        env = DroidLocalHorizonWrapper(_CountingEnv(), max_episode_length=3)
        env.reset()
        for _ in range(2):
            _, _, terminated, truncated, _ = env.step(
                np.zeros(1, dtype=np.float32)
            )
            self.assertFalse(terminated)
            self.assertFalse(truncated)
        _, _, terminated, truncated, info = env.step(
            np.zeros(1, dtype=np.float32)
        )
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["termination_reason"], "local_horizon_reached")
        self.assertTrue(info["local_horizon_reached"])

    def test_zero_horizon_never_terminates(self):
        env = DroidLocalHorizonWrapper(_CountingEnv(), max_episode_length=0)
        env.reset()
        for _ in range(10):
            _, _, terminated, _, _ = env.step(np.zeros(1, dtype=np.float32))
            self.assertFalse(terminated)

    def test_does_not_override_inner_termination(self):
        env = DroidLocalHorizonWrapper(
            _CountingEnv(terminate_at=2), max_episode_length=10
        )
        env.reset()
        env.step(np.zeros(1, dtype=np.float32))
        _, _, terminated, _, info = env.step(np.zeros(1, dtype=np.float32))
        self.assertTrue(terminated)
        self.assertEqual(info["termination_reason"], "stub_session_ended")
        self.assertNotIn("local_horizon_reached", info)


if __name__ == "__main__":
    unittest.main()
