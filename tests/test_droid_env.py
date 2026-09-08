import socket
import threading
import time
import unittest

import numpy as np
import websockets.sync.client
from scipy.spatial.transform import Rotation

from experiments.demo.droid_env import (
    DroidPolicyServerEnv,
    pack_message,
    unpack_message,
)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _protocol_obs(session_id, pose, gripper, hil_mode):
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    return {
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
    def test_msgpack_numpy_compatible_round_trip(self):
        source = {
            "image": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
            "state": np.asarray([1.25, -2.5], dtype=np.float32),
        }
        decoded = unpack_message(pack_message(source))
        np.testing.assert_array_equal(decoded["image"], source["image"])
        np.testing.assert_array_equal(decoded["state"], source["state"])

    def test_client_push_action_reply_and_hil_reconstruction(self):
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
                self.assertEqual(metadata["action_shape"], [1, 7])
                self.assertEqual(metadata["image_resolution"], [32, 32])
                self.assertEqual(metadata["control_hz"], 10.0)
                self.assertEqual(metadata["control_period_ms"], 100.0)
                np.testing.assert_allclose(
                    metadata["policy_to_droid_scale"],
                    [0.01 / 0.075] * 3 + [0.06 / 0.15] * 3,
                )

                pose0 = np.asarray([0, 0, 0, 0, 0, np.pi / 2], dtype=np.float32)
                ws.send(pack_message(_protocol_obs("episode-a", pose0, 0.2, 0)))
                obs0, info0 = env.reset()
                self.assertEqual(info0["session_id"], "episode-a")
                np.testing.assert_array_equal(obs0["state"]["tcp_vel"], np.zeros(6))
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
                ws.send(pack_message(_protocol_obs("episode-a", pose1, 0.8, 1)))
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
                    [1.0, -0.5, 0, 1.0, 0, 0, -1.0],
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


if __name__ == "__main__":
    unittest.main()
