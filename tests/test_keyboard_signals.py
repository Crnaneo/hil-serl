import threading
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import websockets.sync.client

from experiments.demo.droid_env import (
    DroidPolicyServerEnv,
    DroidRewardClassifierWrapper,
    pack_message,
    unpack_message,
)
from experiments.demo.keyboard_signals import KeyboardSignals, KeyboardSignalWrapper
from test_droid_env import _Config, _free_port, _protocol_obs


class _Listener:
    def __init__(self, **kwargs):
        self.stopped = False

    def start(self):
        pass

    def wait(self):
        pass

    def stop(self):
        self.stopped = True

    def join(self, timeout):
        pass


_Keyboard = SimpleNamespace(
    Key=SimpleNamespace(space="space", shift="shift", shift_l="left", shift_r="right"),
    Listener=_Listener,
)


class _Env(gym.Env):
    action_space = gym.spaces.Box(-1, 1, (7,), dtype=np.float32)
    observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)

    def reset(self, **kwargs):
        return np.zeros(1), {}

    def step(self, action):
        return np.zeros(1), 0, False, False, {"succeed": False, "transition_valid": True}


class KeyboardSignalsTest(unittest.TestCase):
    def setUp(self):
        self.signals = KeyboardSignals(_Keyboard)
        self.addCleanup(self.signals.close)

    def tap(self, key):
        self.signals._on_press(key)
        self.signals._on_release(key)

    def test_short_taps_and_both_shift_keys(self):
        self.tap("space")
        self.assertEqual(self.signals.read(), (1, 0))
        self.assertEqual(self.signals.read(), (0, 0))
        for key in ("left", "right", "shift"):
            self.tap(key)
            self.assertEqual(self.signals.read(), (0, 1))

    def test_reset_requires_fresh_space_press_and_release(self):
        self.signals._on_press("space")
        self.signals.begin_reset()
        self.signals._on_press("space")  # OS key repeat must not confirm reset.
        self.signals._on_release("space")
        self.assertFalse(self.signals.reset_confirmed())
        self.tap("left")
        self.assertFalse(self.signals.reset_confirmed())
        self.signals._on_press("space")
        self.assertFalse(self.signals.reset_confirmed())
        self.signals._on_release("space")
        self.assertTrue(self.signals.reset_confirmed())
        self.signals.end_reset()
        self.assertEqual(self.signals.read(), (0, 0))

    def test_manual_success_works_without_classifier(self):
        env = KeyboardSignalWrapper(_Env(), self.signals)
        env.reset()
        self.tap("space")
        _, reward, done, _, info = env.step(np.zeros(7))
        self.assertEqual(reward, 1)
        self.assertTrue(done)
        self.assertTrue(info["succeed"])
        self.assertEqual(info["reward"], 1)

    def test_shift_overrides_manual_and_classifier_success(self):
        env = DroidRewardClassifierWrapper(
            KeyboardSignalWrapper(_Env(), self.signals), lambda obs: 1
        )
        env.reset()
        self.tap("space")
        self.tap("right")
        _, reward, done, _, info = env.step(np.zeros(7))
        self.assertEqual(reward, 0)
        self.assertTrue(done)
        self.assertFalse(info["succeed"])
        self.assertTrue(info["transition_valid"])  # Training still stores failure.
        self.assertEqual(info["termination_reason"], "mark_failure")

    def test_classifier_and_manual_success_are_or_combined(self):
        for manual, prediction in ((True, 0), (False, 1), (False, 0)):
            with self.subTest(manual=manual, prediction=prediction):
                env = DroidRewardClassifierWrapper(
                    KeyboardSignalWrapper(_Env(), self.signals), lambda obs: prediction
                )
                env.reset()
                if manual:
                    self.tap("space")
                _, reward, done, _, info = env.step(np.zeros(7))
                expected = bool(manual or prediction)
                self.assertEqual(reward, int(expected))
                self.assertEqual(done, expected)
                self.assertEqual(info["succeed"], expected)
                self.assertEqual(info["bootstrap_mask"], float(not expected))

    def test_reset_pumps_hold_actions_and_reuses_latest_droid_request(self):
        config = _Config()
        config.POLICY_SERVER_URL = f"ws://127.0.0.1:{_free_port()}"
        base = DroidPolicyServerEnv(config=config)
        env = KeyboardSignalWrapper(base, self.signals)
        self.addCleanup(env.close)
        with websockets.sync.client.connect(
            config.POLICY_SERVER_URL, compression=None, max_size=None, proxy=None
        ) as ws:
            ws.recv()  # metadata
            ws.send(pack_message(_protocol_obs("a", np.zeros(6), 0.2, 0)))
            env.reset()
            self.tap("space")
            results = {}
            step_thread = threading.Thread(
                target=lambda: results.update(step=env.step(np.zeros(7))), daemon=True
            )
            step_thread.start()
            ws.recv()
            ws.send(pack_message(_protocol_obs("a", np.zeros(6), 0.2, 0)))
            step_thread.join(timeout=3)
            self.assertFalse(step_thread.is_alive())
            self.assertTrue(results["step"][2])

            reset_thread = threading.Thread(
                target=lambda: results.update(reset=env.reset()), daemon=True
            )
            reset_thread.start()
            response = unpack_message(ws.recv())
            np.testing.assert_array_equal(response["actions"][0, :6], np.zeros(6))
            self.assertAlmostEqual(float(response["actions"][0, 6]), 0.2)
            self.tap("space")  # separate reset confirmation
            reset_pose = np.asarray([0.2, 0.1, 0, 0, 0, 0])
            ws.send(pack_message(_protocol_obs("a", reset_pose, 0.2, 1)))
            reset_thread.join(timeout=3)
            self.assertFalse(reset_thread.is_alive())
            np.testing.assert_allclose(results["reset"][0]["state"]["tcp_pose"], 0)
            np.testing.assert_allclose(base._reset_pose, reset_pose)
            self.assertEqual(self.signals.read(), (0, 0))

            # The pending request receives exactly one response next episode.
            next_thread = threading.Thread(
                target=lambda: results.update(next=env.step(np.zeros(7))), daemon=True
            )
            next_thread.start()
            ws.recv()
            ws.send(pack_message(_protocol_obs("a", reset_pose, 0.2, 0)))
            next_thread.join(timeout=3)
            self.assertFalse(next_thread.is_alive())
            self.assertFalse(results["next"][2])
            self.assertEqual(results["next"][1], 0)


if __name__ == "__main__":
    unittest.main()
