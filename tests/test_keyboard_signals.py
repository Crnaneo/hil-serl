import threading
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import websockets.sync.client

from experiments.demo.droid_env import (
    DroidPolicyServerEnv,
    DroidRewardClassifierWrapper,
    DroidLocalHorizonWrapper,
    DroidEpisodeMetadataWrapper,
    pack_message,
    unpack_message,
)
from experiments.demo.keyboard_signals import KeyboardSignals, KeyboardSignalWrapper
from experiments.demo.stdin_keyboard import KeyCode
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

    def test_stop_key_truncates_and_direct_f_still_fails(self):
        for key, terminated, truncated, mask in (("t", False, True, 1.), ("f", True, False, 0.)):
            with self.subTest(key=key):
                env = KeyboardSignalWrapper(_Env(), self.signals)
                env.reset()
                self.tap(KeyCode(key))
                _, reward, term, trunc, info = env.step(np.zeros(7))
                self.assertEqual((reward, term, trunc, info["bootstrap_mask"]), (0, terminated, truncated, mask))

    def test_failure_overrides_stop_and_success(self):
        env = DroidRewardClassifierWrapper(KeyboardSignalWrapper(_Env(), self.signals), lambda _: 1)
        env.reset()
        for key in (KeyCode("t"), "space", KeyCode("f")):
            self.tap(key)
        _, reward, term, trunc, info = env.step(np.zeros(7))
        self.assertEqual((reward, term, trunc, info["bootstrap_mask"]), (0, True, False, 0.))
        self.assertEqual(info["termination_reason"], "mark_failure")

    def test_classifier_success_overrides_early_stop(self):
        env = DroidRewardClassifierWrapper(KeyboardSignalWrapper(_Env(), self.signals), lambda _: 1)
        env.reset()
        self.tap(KeyCode("t"))
        _, reward, term, trunc, info = env.step(np.zeros(7))
        self.assertEqual((reward, term, trunc, info["bootstrap_mask"]), (1, True, False, 0.))
        self.assertEqual(info["termination_reason"], "classifier_success")

    def test_stop_is_latched_and_cleared_during_reset(self):
        self.tap(KeyCode("T"))
        self.assertEqual(self.signals.read(include_stop=True), (0, 0, 1))
        self.assertEqual(self.signals.read(include_stop=True), (0, 0, 0))
        self.tap(KeyCode("t"))
        self.signals.begin_reset()
        self.tap(KeyCode("t"))
        self.signals.end_reset()
        self.assertEqual(self.signals.read(include_stop=True), (0, 0, 0))

    def test_deadline_checks_final_image_and_records_final_semantics(self):
        for success in (False, True):
            with self.subTest(success=success):
                base = _Env()
                base.curr_path_length = base.max_episode_length = 130
                env = DroidEpisodeMetadataWrapper(DroidRewardClassifierWrapper(
                    DroidLocalHorizonWrapper(KeyboardSignalWrapper(base, self.signals), 130),
                    lambda _: success), classifier_version="test-classifier")
                _, reset_info = env.reset()
                self.tap(KeyCode("t"))  # The deadline must still win over an early-stop key.
                _, reward, term, trunc, info = env.step(np.zeros(7))
                self.assertEqual((reward, term, trunc, info["bootstrap_mask"]), (int(success), True, False, 0.))
                self.assertEqual(info["succeed"], success)
                self.assertEqual(info["termination_reason"], "classifier_success" if success else "local_horizon_reached")
                self.assertEqual(info["actor_episode_id"], reset_info["actor_episode_id"])
                self.assertEqual(info["episode_step"], 130)
                self.assertEqual(info["classifier_version"], "test-classifier")

    def test_classifier_hold_labels_every_frame_without_ending_or_pausing(self):
        from unittest.mock import Mock

        base = _Env()
        base.rtc_enabled = True
        base.pause_policy = Mock()
        env = KeyboardSignalWrapper(base, self.signals, success_terminates=False)
        env.reset()
        self.signals._on_press("space")
        for _ in range(4):
            _, reward, done, truncated, info = env.step(np.zeros(7))
            self.assertEqual(reward, 1)
            self.assertEqual(info["reward"], 1)
            self.assertFalse(done or truncated)
        base.pause_policy.assert_not_called()
        self.signals._on_release("space")
        _, reward, done, _, info = env.step(np.zeros(7))
        self.assertEqual(reward, 0)
        self.assertEqual(info["reward"], 0)
        self.assertFalse(done)
        self.tap("shift")
        _, _, done, _, info = env.step(np.zeros(7))
        self.assertTrue(done)
        self.assertEqual(info["termination_reason"], "mark_failure")
        base.pause_policy.assert_called()

    def test_classifier_terminal_space_repeats_do_not_cycle_resets(self):
        env = KeyboardSignalWrapper(_Env(), self.signals, success_terminates=False)
        env.reset()
        # stdin synthesizes a release for every repeat byte while held.
        for _ in range(10):
            self.tap("space")
            _, reward, done, truncated, info = env.step(np.zeros(7))
            self.assertEqual(reward, 1)
            self.assertEqual(info["reward"], 1)
            self.assertFalse(done or truncated)

    def test_rtc_keys_pause_without_waiting_for_gym_step(self):
        from unittest.mock import Mock
        base = _Env()
        base.rtc_enabled = True
        base.pause_policy = Mock()
        KeyboardSignalWrapper(base, self.signals)
        for key in ("space", "shift", KeyCode("t")):
            base.pause_policy.reset_mock()
            self.tap(key)
            base.pause_policy.assert_called_once_with(discard_transitions=False)
        self.signals.begin_reset()
        base.pause_policy.reset_mock()
        self.tap("space")
        base.pause_policy.assert_not_called()
        self.assertTrue(self.signals.reset_confirmed())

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


class _RTCEnv(_Env):
    """Empty RTC steps until a queued executed transition becomes valid."""

    def __init__(self, empty_steps):
        self.unwrapped_rtc = SimpleNamespace(rtc_enabled=True, pause_policy=lambda **kwargs: None)
        self.empty_steps = empty_steps
        self.calls = 0

    @property
    def unwrapped(self):
        return self.unwrapped_rtc

    def step(self, action):
        self.calls += 1
        valid = self.calls > self.empty_steps
        return np.full(1, self.calls), 0, False, False, {"succeed": False, "transition_valid": valid}


class RTCTerminalRowTest(unittest.TestCase):
    def setUp(self):
        self.signals = KeyboardSignals(_Keyboard)
        self.addCleanup(self.signals.close)

    def press(self, env, key):
        env.reset()
        self.signals._on_press(key)
        self.signals._on_release(key)
        return env.step(np.zeros(7))

    def test_failure_key_on_empty_rtc_step_ends_on_the_next_executed_transition(self):
        base = _RTCEnv(empty_steps=2)
        obs, reward, done, _, info = self.press(KeyboardSignalWrapper(base, self.signals), "left")
        self.assertTrue(done and info["transition_valid"])
        self.assertEqual((info["mark"], reward, info["termination_reason"]), (1, 0, "mark_failure"))
        self.assertEqual(obs[0], 3)  # The third step was the first valid one.

    def test_success_key_on_empty_rtc_step_keeps_its_reward(self):
        obs, reward, done, _, info = self.press(KeyboardSignalWrapper(_RTCEnv(1), self.signals), "space")
        self.assertTrue(done and info["transition_valid"] and info["succeed"])
        self.assertEqual((reward, info["termination_reason"]), (1, "manual_reward"))

    def test_no_executed_transition_within_wait_still_ends_the_episode(self):
        import experiments.demo.keyboard_signals as ks
        old, ks.RTC_TERMINAL_WAIT_S = ks.RTC_TERMINAL_WAIT_S, 0.05
        self.addCleanup(setattr, ks, "RTC_TERMINAL_WAIT_S", old)
        _, _, done, _, info = self.press(KeyboardSignalWrapper(_RTCEnv(10 ** 9), self.signals), "left")
        self.assertTrue(done)
        self.assertFalse(info["transition_valid"])
