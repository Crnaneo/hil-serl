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
