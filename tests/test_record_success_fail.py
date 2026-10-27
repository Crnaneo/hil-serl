"""Exercise classifier recording and saved images without robot hardware."""

import ast
import copy
import datetime
import os
from pathlib import Path
import pickle
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class RecordSuccessFailTest(unittest.TestCase):
    def record(self, frames, environment=None, successes_needed=1, expected_error=None):
        path = Path(__file__).resolve().parents[1] / "examples/record_success_fail.py"
        source = ast.parse(path.read_text())
        source.body = [node for node in source.body
                       if getattr(node, "name", "") in {"CollectionPause", "main"}]
        progress = Mock()
        keyboard = SimpleNamespace(Listener=Mock(return_value=Mock()))

        class Env:
            action_space = SimpleNamespace(sample=lambda: np.zeros(7))
            resets = 0

            def reset(self):
                self.resets += 1
                return {"wrist": np.array([0])}, {}

            def step(self, action):
                if not frames:
                    raise KeyboardInterrupt
                frame = frames.pop(0)
                if isinstance(frame, Exception):
                    raise frame
                pixel, info, key = frame
                if key:
                    keyboard.Listener.call_args.kwargs["on_press"](
                        SimpleNamespace(char=key)
                    )
                done = bool(info.get("reward") or info.get("mark")
                            or info.get("termination_reason") == "droid_session_ended")
                return {"wrist": np.array([pixel])}, int(bool(info.get("reward"))), done, False, info

            close = Mock()

        env = environment if environment is not None else Env()
        namespace = dict(
            np=np, os=os, copy=copy, pkl=pickle, datetime=datetime,
            threading=threading, tqdm=progress,
            CONFIG_MAPPING={"demo": lambda: SimpleNamespace(get_environment=lambda **kwargs: env)},
            FLAGS=SimpleNamespace(exp_name="demo", successes_needed=successes_needed),
        )
        exec(compile(source, str(path), "exec"), namespace)
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with patch("experiments.demo.stdin_keyboard.select_keyboard_module", return_value=keyboard):
                    if expected_error is None:
                        namespace["main"](None)
                    else:
                        with self.assertRaisesRegex(expected_error[0], expected_error[1]):
                            namespace["main"](None)
                saved = {"success": [], "failure": []}
                for kind in saved:
                    for file in Path("classifier_data").glob(f"*_{kind}_*.pkl"):
                        with file.open("rb") as stream:
                            saved[kind].extend(pickle.load(stream))
            finally:
                os.chdir(previous_cwd)
        return saved, progress, env

    def test_rtc_hold_collects_multiple_success_frames_without_reset(self):
        from experiments.demo.droid_rtc_env import DroidRTCServerEnv
        from experiments.demo.keyboard_signals import KeyboardSignals, KeyboardSignalWrapper
        from test_droid_rtc_env import RTCConfig, request
        from test_keyboard_signals import _Keyboard

        base = DroidRTCServerEnv(fake_env=True, config=RTCConfig(), classifier_data_collection=True)
        self.addCleanup(base.close)
        base._infer(request())
        signals = KeyboardSignals(_Keyboard)
        self.addCleanup(signals.close)

        class HoldSpace(KeyboardSignalWrapper):
            resets = 0

            def reset(self, **kwargs):
                self.resets += 1
                return super().reset(**kwargs)

            def step(self, action):
                signals._on_press("space")
                return super().step(action)

        env = HoldSpace(base, signals, success_terminates=False)
        saved, progress, _ = self.record([], env, successes_needed=3)
        self.assertEqual(len(saved["success"]), 3)
        self.assertEqual(saved["failure"], [])
        self.assertEqual(env.resets, 1)
        self.assertEqual(progress.return_value.update.call_count, 3)
        for sample in saved["success"]:
            self.assertFalse(sample["dones"])
            self.assertEqual(sample["masks"], 1)

    def test_real_rtc_keyboard_path_counts_space_without_execution_feedback(self):
        from experiments.demo.droid_rtc_env import DroidRTCServerEnv
        from experiments.demo.keyboard_signals import KeyboardSignals, KeyboardSignalWrapper
        from test_droid_rtc_env import RTCConfig, request
        from test_keyboard_signals import _Keyboard

        base = DroidRTCServerEnv(fake_env=True, config=RTCConfig())
        self.addCleanup(base.close)
        base._infer(request())
        signals = KeyboardSignals(_Keyboard)
        self.addCleanup(signals.close)

        class PressSpace(KeyboardSignalWrapper):
            def step(self, action):
                # A fresh camera observation exists, but no executed-command
                # transition is queued when Space pauses RTC inference.
                base._infer(request(pose=[.03, 0, 0, 0, 0, 0]))
                signals._on_press("space")
                signals._on_release("space")
                return super().step(action)

        saved, _, _ = self.record([], PressSpace(base, signals))
        self.assertEqual(len(saved["success"]), 1)
        self.assertEqual(saved["failure"], [])
        self.assertAlmostEqual(float(saved["success"][0]["observations"]["state"]["tcp_pose"][0]), .03)

    def test_space_on_rtc_heartbeat_saves_current_success_image(self):
        saved, progress, env = self.record([
            (10, {"transition_valid": True}, None),
            (20, {"transition_valid": False, "transition_invalid_reason": "awaiting_executed_command",
                  "reward": 1, "termination_reason": "manual_reward"}, None),
        ])
        self.assertEqual(len(saved["success"]), 1)
        self.assertEqual(len(saved["failure"]), 1)
        sample = saved["success"][0]
        np.testing.assert_array_equal(sample["observations"]["wrist"], [20])
        self.assertEqual(sample["rewards"], 1)
        self.assertTrue(sample["dones"])
        self.assertEqual(sample["masks"], 0)
        progress.return_value.update.assert_called_once_with(1)
        self.assertEqual(env.resets, 1)

    def test_valid_success_also_labels_current_image(self):
        saved, _, _ = self.record([(30, {"transition_valid": True, "reward": 1}, None)])
        np.testing.assert_array_equal(saved["success"][0]["observations"]["wrist"], [30])

    def test_classifier_observations_provide_negative_images_without_action_replay(self):
        saved, _, _ = self.record([
            (10, {"transition_valid": False, "classifier_observation_valid": True}, None),
            (20, {"transition_valid": False, "classifier_observation_valid": True, "reward": 1}, None),
        ])
        self.assertEqual(len(saved["success"]), 1)
        self.assertEqual(len(saved["failure"]), 1)
        np.testing.assert_array_equal(saved["failure"][0]["observations"]["wrist"], [10])
        np.testing.assert_array_equal(saved["success"][0]["observations"]["wrist"], [20])

    def test_runtime_error_saves_pending_frames_and_preserves_original_exception(self):
        saved, _, env = self.record([
            (10, {"transition_valid": True}, None),
            (20, {"transition_valid": True, "reward": 1}, None),
            (30, {"transition_valid": True}, None),
            RuntimeError("RTC feedback ingress failed"),
        ], successes_needed=2, expected_error=(RuntimeError, "RTC feedback ingress failed"))
        self.assertEqual(len(saved["success"]), 1)
        self.assertEqual(len(saved["failure"]), 2)
        np.testing.assert_array_equal(saved["failure"][-1]["observations"]["wrist"], [0])
        env.close.assert_called_once()

    def test_pause_discards_heartbeat_success_until_fresh_resumed_step(self):
        saved, progress, _ = self.record([
            (10, {"transition_valid": False, "transition_invalid_reason": "awaiting_executed_command",
                  "reward": 1}, "1"),
            (20, {"transition_valid": True}, "2"),
            (30, {"transition_valid": True, "reward": 1}, None),
        ])
        self.assertEqual(len(saved["success"]), 1)
        self.assertEqual(saved["failure"], [])
        np.testing.assert_array_equal(saved["success"][0]["observations"]["wrist"], [30])
        self.assertTrue(any("暂停区间" in str(call) for call in progress.write.call_args_list))

    def test_session_boundary_and_unlabelled_heartbeat_do_not_create_samples(self):
        saved, progress, _ = self.record([
            (10, {"transition_valid": False, "transition_invalid_reason": "awaiting_executed_command"}, None),
            (20, {"transition_valid": False, "reward": 1,
                  "termination_reason": "droid_session_ended"}, None),
        ])
        self.assertEqual(saved, {"success": [], "failure": []})
        progress.return_value.update.assert_not_called()

    def test_force_failure_overrides_space(self):
        saved, _, _ = self.record([(10, {"transition_valid": True, "reward": 1, "mark": 1}, None)])
        self.assertEqual(saved["success"], [])
        self.assertEqual(len(saved["failure"]), 1)


if __name__ == "__main__":
    unittest.main()
