"""Exercise the recording loop without importing robot/training backends."""

import ast
import copy
import datetime
import os
from pathlib import Path
import pickle
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np

from experiments.demo.droid_env import DroidPolicyServerEnv, _PolicyRequest
from experiments.demo.droid_env import EEF_CONTROL_PROTOCOL
from experiments.demo.two_frame_replay import TwoFrameReplay
from test_droid_absolute_protocol import _v2_obs
from test_droid_env import _Config, _protocol_obs


class _SuccessfulEpisode(gym.Wrapper):
    def reset(self, **kwargs):
        if self.env.curr_path_length == 3:
            # Older recording loops reset once more after the final success.
            return copy.deepcopy(self.env._current_obs), {}
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        if self.env.curr_path_length == 3:
            reward, done = 1, True
            info.update(succeed=True, reward=1)
        return obs, reward, done, truncated, info


class RecordDemosTest(unittest.TestCase):
    def test_rtc_demo_saves_execution_pre_observation_and_actual_human_command(self):
        self._rtc_successful_demo(False)

    def test_rtc_space_on_heartbeat_terminates_last_real_sample(self):
        self._rtc_successful_demo(True)

    def _rtc_successful_demo(self, terminal_on_heartbeat):
        from experiments.demo.droid_rtc_env import DroidRTCServerEnv, require_rtc_replay
        from test_droid_rtc_env import RTCConfig, request, transition

        base = DroidRTCServerEnv(fake_env=True, config=RTCConfig())
        self.addCleanup(base.close)
        base._infer(request())
        class SuccessfulRTC(gym.Wrapper):
            calls = 0

            def step(self, action):
                self.calls += 1
                if self.calls == 1:
                    base._feedback(transition(before_pose=[.03, 0, 0, 0, 0, 0],
                                              target=[.05, 0, 0, 0, 0, 0, 1]))
                obs, _, _, _, info = self.env.step(action)
                if terminal_on_heartbeat and self.calls == 1:
                    return obs, 0, False, False, info
                info.update(succeed=True, reward=1)
                return obs, 1, True, False, info

        path = Path(__file__).resolve().parents[1] / "examples/record_demos.py"
        source = ast.parse(path.read_text())
        source.body = [node for node in source.body if getattr(node, "name", "") in {"main", "_assert_images_valid"}]
        config = SimpleNamespace(get_environment=lambda **kwargs: SuccessfulRTC(base),
                                 DROID_RTC_ENABLED=True, DROID_REPLAY_OBSERVATION_DELAY_STEPS=0)
        namespace = dict(np=np, os=os, copy=copy, pkl=pickle, datetime=datetime, tqdm=Mock(),
                         CONFIG_MAPPING={"demo": lambda: config}, require_rtc_replay=require_rtc_replay,
                         FLAGS=SimpleNamespace(exp_name="demo", use_classifier=False, load_cache=False, successes_needed=1),
                         _save_cache=Mock(), _clear_cache=Mock())
        exec(compile(source, str(path), "exec"), namespace)
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                namespace["main"](None)
                with next(Path("demo_data").glob("*.pkl")).open("rb") as stream:
                    saved = pickle.load(stream)
            finally:
                os.chdir(previous_cwd)
        self.assertEqual(len(saved), 1)
        self.assertAlmostEqual(float(saved[0]["observations"]["state"]["tcp_pose"][0]), .03)
        np.testing.assert_allclose(saved[0]["actions"], [.1, 0, 0, 0, 0, 0, -1], atol=1e-7)
        self.assertEqual(saved[0]["rewards"], 1)
        self.assertTrue(saved[0]["dones"])
        self.assertEqual(saved[0]["masks"], 0)
        if terminal_on_heartbeat:
            self.assertTrue(saved[0]["infos"]["terminal_signal_on_heartbeat"])
        require_rtc_replay(saved[0], "recorded RTC demo", base.action_scale)

    def test_v3_demo_pairs_hil_and_policy_with_second_following_frame(self):
        class Config(_Config):
            DROID_REPLAY_OBSERVATION_DELAY_STEPS = 2
            discount = 0.99

        env = DroidPolicyServerEnv(fake_env=True, config=Config())
        self.addCleanup(env.close)
        frames = [
            _v2_obs(0, delta=[0.005, 0, 0, 0, 0, 0], valid=True),
            _v2_obs(1, valid=False),
            _v2_obs(2, valid=True),
            _v2_obs(3, valid=False),
        ]
        for step, frame in enumerate(frames):
            frame["observation/exterior_image_0_left"] = np.full((32, 32, 3), step + 1, np.uint8)
            env._events.put(_PolicyRequest(1, "s", frame, queue.Queue(), time.perf_counter()))
        path = Path(__file__).resolve().parents[1] / "examples/record_demos.py"
        source = ast.parse(path.read_text())
        source.body = [node for node in source.body
                       if getattr(node, "name", "") in {"main", "_assert_images_valid"}]
        namespace = dict(
            np=np, os=os, copy=copy, pkl=pickle, datetime=datetime, tqdm=Mock(),
            CONFIG_MAPPING={"demo": lambda: SimpleNamespace(get_environment=lambda **kwargs: _SuccessfulEpisode(env),
                                                               DROID_REPLAY_OBSERVATION_DELAY_STEPS=2, discount=0.99)},
            FLAGS=SimpleNamespace(exp_name="demo", use_classifier=True,
                                  load_cache=False, successes_needed=1),
            _save_cache=Mock(), _clear_cache=Mock(), TwoFrameReplay=TwoFrameReplay,
            EEF_CONTROL_PROTOCOL=EEF_CONTROL_PROTOCOL,
        )
        exec(compile(source, str(path), "exec"), namespace)
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                namespace["main"](None)
                with next(Path("demo_data").glob("*.pkl")).open("rb") as stream:
                    transitions = pickle.load(stream)
            finally:
                os.chdir(previous_cwd)
        self.assertEqual(len(transitions), 2)
        first, second = transitions
        self.assertEqual(first["infos"]["replay_observation_delay_steps"], 2)
        self.assertEqual((first["infos"]["action_step"], first["infos"]["replay_next_action_step"]), (0, 2))
        self.assertEqual((second["infos"]["action_step"], second["infos"]["replay_next_action_step"]), (1, 3))
        self.assertAlmostEqual(first["actions"][0], 0.5)
        self.assertFalse(second["infos"]["hil_action_valid"])
        self.assertEqual(first["masks"], 0.99)
        self.assertEqual(second["masks"], 0)
        self.assertEqual(second["rewards"], 0.99)
        self.assertEqual(int(first["observations"]["images"]["exterior_0"][0, 0, 0]), 1)
        self.assertEqual(int(first["next_observations"]["images"]["exterior_0"][0, 0, 0]), 3)

    def test_saved_demo_uses_same_step_hil_commands_without_gain(self):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        self.addCleanup(env.close)
        pose = [0, 0, 0, 0, 0, np.pi / 2]
        raw = np.array([0.0025, 0.005, 0, 0, 0.03, 0], np.float32)
        # No arm motion at all: recording must use the target label. The
        # middle transition lacks a label and must not reach the demo file.
        frames = (
            _protocol_obs("s", pose, 0.2, 0, hil_action=raw, hil_action_valid=True),
            _protocol_obs("s", pose, 0.8, 1),
            _protocol_obs("s", pose, 0.8, 1,
                          hil_action=np.zeros(6), hil_action_valid=True),
            _protocol_obs("s", pose, 0.8, 1,
                          hil_action=np.zeros(6), hil_action_valid=False),
        )
        for obs in frames:
            env._events.put(_PolicyRequest(1, "s", obs, queue.Queue(), time.perf_counter()))

        path = Path(__file__).resolve().parents[1] / "examples/record_demos.py"
        source = ast.parse(path.read_text())
        source.body = [node for node in source.body
                       if getattr(node, "name", "") in {"main", "_assert_images_valid"}]
        save_cache = Mock()
        config = SimpleNamespace(get_environment=lambda **kwargs: _SuccessfulEpisode(env))
        namespace = dict(
            np=np, os=os, copy=copy, pkl=pickle, datetime=datetime, tqdm=Mock(),
            CONFIG_MAPPING={"demo": lambda: config},
            FLAGS=SimpleNamespace(exp_name="demo", use_classifier=True,
                                  load_cache=False, successes_needed=1),
            _save_cache=save_cache, _clear_cache=Mock(),
        )
        exec(compile(source, str(path), "exec"), namespace)
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                # A stale launch environment must never magnify new labels.
                with patch.dict(os.environ, {"HIL_INTERVENTION_ACTION_GAIN": "1.6"}):
                    namespace["main"](None)
                files = list(Path("demo_data").glob("*.pkl"))
                self.assertEqual(len(files), 1)
                with files[0].open("rb") as stream:
                    transitions = pickle.load(stream)
            finally:
                os.chdir(previous_cwd)

        self.assertEqual(len(transitions), 2)
        np.testing.assert_allclose(
            transitions[0]["actions"], [0.5, -0.25, 0, 0.5, 0, 0, -1], atol=1e-6,
        )
        np.testing.assert_array_equal(transitions[0]["infos"]["hil_action"], raw)
        np.testing.assert_array_equal(transitions[1]["actions"], np.zeros(7))
        self.assertTrue(transitions[1]["infos"]["hil_action_valid"])
        self.assertTrue(transitions[1]["dones"])
        self.assertEqual(transitions[1]["masks"], 0)
        self.assertEqual(transitions[1]["rewards"], 1)
