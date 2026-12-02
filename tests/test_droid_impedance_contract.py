"""Current impedance action semantics; optional checks against a DROID checkout.

Set DROID_INFRA_ROOT to run the real PC2 target conversion without robot access.
"""

import ast
import copy
import json
import os
from pathlib import Path
import queue
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.demo.droid_env import (
    DroidPolicyServerEnv, _PolicyRequest, require_replay_action_scale,
)
from test_droid_absolute_protocol import _v2_obs


def current_config():
    # Read the production config without importing the learner/JAX stack.
    path = Path(__file__).resolve().parents[1] / "examples/experiments/demo/config.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EnvConfig"]
    namespace = {"os": os, "json": json}
    with patch.dict(os.environ):
        os.environ.pop("HIL_SERL_EEF_TARGET_LIMIT_MODE", None)
        exec(compile(tree, str(path), "exec"), namespace)
    return namespace["EnvConfig"]()


class ImpedanceContractTest(unittest.TestCase):
    def _env(self):
        env = DroidPolicyServerEnv(fake_env=True, config=current_config())
        self.addCleanup(env.close)
        return env

    def _pair(self, env, pose, *, delta=None):
        frames = [_v2_obs(0, pose=pose, delta=delta, valid=delta is not None),
                  _v2_obs(1, pose=pose, valid=False)]
        if delta is not None:
            frames[0]["observation/hil_action"] = (np.asarray(delta) / 0.2).astype(np.float32)
        requests = []
        for frame in frames:
            request = _PolicyRequest(1, "s", frame, queue.Queue(), time.perf_counter())
            env._events.put(request)
            requests.append(request)
        env.reset()
        return requests

    def test_default_handshake_uses_full_native_impedance_range(self):
        env = self._env()
        metadata = env._server_metadata()
        self.assertEqual(current_config().ACTION_SCALE, 0.2)
        self.assertEqual(metadata["eef_target_limit_mode"], "bounded")
        np.testing.assert_array_equal(env.action_scale, [0.2] * 6)
        np.testing.assert_array_equal(env.droid_action_scale, [0.2] * 6)
        np.testing.assert_array_equal(metadata["policy_to_droid_scale"], [1] * 6)
        self.assertEqual(metadata["action_shape"], [1, 7])
        self.assertEqual(metadata["control_hz"], 10)
        self.assertEqual(metadata["exec_horizon"], 1)
        self.assertEqual(metadata["replay_observation_delay_steps"], 0)
        self.assertNotIn("requires_step_synchronous_execution", metadata)
        minimal = SimpleNamespace(POLICY_SERVER_URL=None, CAMERA_MAPPING={})
        fallback = DroidPolicyServerEnv(fake_env=True, config=minimal)
        self.addCleanup(fallback.close)
        np.testing.assert_array_equal(fallback.action_scale, env.action_scale)
        np.testing.assert_array_equal(fallback.droid_action_scale, env.droid_action_scale)

    def test_backend_execution_scale_and_limit_mode_are_checked_on_observation(self):
        env = self._env()
        frame = _v2_obs(0, valid=False)
        frame["observation/eef_action_scale"] = np.full(6, 0.2, dtype=np.float64)
        frame["observation/eef_target_limit_mode"] = "bounded"
        env._construct_obs(frame)
        for key, value in (("observation/eef_action_scale", [0.075] * 3 + [0.15] * 3),
                           ("observation/eef_action_scale", [0.2] * 5),
                           ("observation/eef_action_scale", [np.nan] * 6)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                env._construct_obs({**frame, key: value})
        # DROID's executed limit mode is adopted instead of rejected.
        env._construct_obs({**frame, "observation/eef_target_limit_mode": "unbounded"})
        self.assertEqual(env.eef_target_limit_mode, "unbounded")
        env._construct_obs(frame)
        self.assertEqual(env.eef_target_limit_mode, "bounded")
        # Current DROID sends both aliases; either one is accepted alone.
        frame["eef_action_scale"] = frame.pop("observation/eef_action_scale")
        frame["eef_target_limit_mode"] = frame.pop("observation/eef_target_limit_mode")
        env._construct_obs(frame)

    def test_async_snapshots_receive_actions_without_overriding_droid_mode(self):
        for alias in ("control_mode", "observation/control_mode"):
            env = self._env()
            requests = []
            for step, mode in ((0, "RESUMING"), (1, "POLICY"), (4, "HUMAN")):
                frame = _v2_obs(step, valid=False)
                frame[alias] = mode
                request = _PolicyRequest(1, "s", frame, queue.Queue(), time.perf_counter())
                env._events.put(request)
                requests.append(request)
            with self.subTest(alias=alias):
                env.reset()
                info = env.step(np.zeros(7))[-1]
                self.assertTrue(info["transition_valid"])
                self.assertEqual(requests[0].response.get_nowait()["actions"].shape, (1, 7))
                # Inference remains available across asynchronous step gaps;
                # the existing replay guard still excludes unpaired transitions.
                info = env.step(np.zeros(7))[-1]
                self.assertFalse(info["transition_valid"])
                self.assertEqual(info["transition_invalid_reason"], "nonconsecutive_action_step")
                self.assertEqual(requests[1].response.get_nowait()["actions"].shape, (1, 7))

    def test_full_scale_policy_and_hil_match_at_rotated_reference(self):
        pose = np.array([0.2, 0.1, 0.4, 0.2, -0.4, 0.7])
        rotation = Rotation.from_euler("xyz", pose[3:])
        action = np.array([1., 0, 0, 0, -1., 0, 0])
        delta = np.r_[rotation.apply(action[:3] * 0.2), rotation.apply(action[3:6] * 0.2)]
        env = self._env()
        requests = self._pair(env, pose, delta=delta)
        info = env.step(action)[-1]
        wire = requests[0].response.get_nowait()["actions"][0]
        np.testing.assert_allclose(wire[:6] * 0.2, delta, atol=2e-8)
        np.testing.assert_allclose(info["intervene_action"], action, atol=2e-7)
        np.testing.assert_allclose(info["executed_policy_action"], action, atol=2e-7)
        require_replay_action_scale({"infos": info}, env.action_scale, "new demo")

    def test_group_norm_and_workspace_clips_are_reflected_in_replay(self):
        env = self._env()
        pose = np.array([0.99, 0.2, 0.5, 0, 0, 0])
        requests = self._pair(env, pose)
        info = env.step([1, 1, 1, 1, 1, 1, -1])[-1]
        wire = requests[0].response.get_nowait()["actions"][0]
        self.assertAlmostEqual(float(wire[0]), 0.05, places=6)
        np.testing.assert_allclose(wire[1:6], 1 / np.sqrt(3), atol=1e-7)
        np.testing.assert_allclose(info["executed_policy_action"][:6], wire[:6], atol=1e-7)
        self.assertEqual(wire[6], 1)
        self.assertEqual(info["executed_policy_action"][6], -1)

    def test_replay_rejects_old_or_missing_scale_metadata(self):
        for scale in (None, [0.01] * 3 + [0.06] * 3, [0.2] * 7, [np.nan] * 6):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "policy_eef_delta_scale"):
                    require_replay_action_scale({"infos": {"policy_eef_delta_scale": scale}}, [0.2] * 6, "old demo")

    def test_nonfinite_scales_and_invalid_workspace_are_rejected(self):
        for key, value in (("DROID_TRANSLATION_DELTA_SCALE", np.nan),
                           ("HIL_SERL_ROTATION_DELTA_SCALE", np.inf),
                           ("DROID_WORKSPACE_MIN", [1, 1, 1.5])):
            config = current_config()
            setattr(config, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                DroidPolicyServerEnv(fake_env=True, config=config)

    def test_actor_buffer_keeps_scale_metadata_for_learner_resume(self):
        path = Path(__file__).resolve().parents[1] / "examples/train_rlpd.py"
        tree = ast.parse(path.read_text())
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                     and node.name in ("_commit_transition", "_require_two_frame_replay")]
        namespace = dict(
            copy=copy, data_store=Mock(), intvn_data_store=Mock(),
            transitions=[], demo_transitions=[],
            config=SimpleNamespace(setup_mode="single-arm-learned-gripper"),
            learned_single_gripper=True, gripper_deadband=0.,
            _prepare_transition_for_replay=lambda tr, **kwargs: tr,
            require_replay_action_scale=require_replay_action_scale,
        )
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        info = {"replay_observation_delay_steps": 2, "action_step": 1,
                "replay_next_action_step": 3, "grasp_penalty": -0.02,
                "policy_eef_delta_scale": [0.2] * 6, "droid_eef_delta_scale": [0.2] * 6}
        namespace["_commit_transition"]({}, np.zeros(7), {}, 0, False, info, True)
        online, intervention = namespace["transitions"][0], namespace["demo_transitions"][0]
        for saved in (online, intervention):
            namespace["_require_two_frame_replay"](saved, "new buffer", np.full(6, 0.2))
            np.testing.assert_array_equal(saved["infos"]["droid_eef_delta_scale"], [0.2] * 6)
        online["infos"]["policy_eef_delta_scale"] = [0.01] * 3 + [0.06] * 3
        with self.assertRaisesRegex(ValueError, "policy_eef_delta_scale"):
            namespace["_require_two_frame_replay"](online, "old buffer", np.full(6, 0.2))

    @unittest.skipUnless(os.environ.get("DROID_INFRA_ROOT"), "Set DROID_INFRA_ROOT for PC2 integration")
    def test_real_pc2_policy_and_independent_hil_limits_reconstruct_replay(self):
        root = Path(os.environ["DROID_INFRA_ROOT"])
        sys.path.insert(0, str(root))
        self.addCleanup(sys.path.remove, str(root))
        from droid.evaluation.eef_actions import EEFActionContract
        from droid.robot_ik.eef_geometry import eef_pose_error

        backend = json.loads((root / "config/fr3/cartesian_impedance.json").read_text())
        env = self._env()
        contract = EEFActionContract(env._server_metadata(), require_hil=True)
        self.assertEqual(backend["translation_action_scale"], env.translation_delta_scale)
        self.assertEqual(backend["rotation_action_scale"], env.rotation_delta_scale)
        np.testing.assert_array_equal(env.workspace[0], backend["controller"]["workspace_min"])
        np.testing.assert_array_equal(env.workspace[1], backend["controller"]["workspace_max"])
        contract.configure_action_scale(backend["translation_action_scale"], backend["rotation_action_scale"])
        contract.configure_workspace(*env.workspace)
        contract.configure_hil_step_limits(backend["hil_translation_step_limit_m"], backend["hil_rotation_step_limit_rad"])
        rng = np.random.default_rng(42)
        for _ in range(40):
            pose = np.r_[rng.uniform([0.8, -0.1, 0.2], [0.99, 0.1, 0.4]),
                         Rotation.random(random_state=rng).as_euler("xyz")]
            state = {"cartesian_position": pose, "gripper_position": 0.4}
            frame = _v2_obs(0, pose=pose, valid=False)
            env._current_protocol_obs = frame
            env.eef_control_protocol = frame["eef_control_protocol"]
            env._construct_obs(frame)
            wire, replay = env._wire_action(np.r_[rng.uniform(-1, 1, 6), -1])
            target, _ = contract.policy_target(wire, state)
            rotation = Rotation.from_euler("xyz", pose[3:])
            delta = eef_pose_error(target[:6], pose)
            np.testing.assert_allclose(np.r_[rotation.inv().apply(delta[:3]), rotation.inv().apply(delta[3:])] / env.action_scale,
                                       replay[:6], atol=2e-7)
            self.assertEqual(target[6], 1)
            human_target, label = contract.human_target(np.r_[pose[:3] + [0.4, -0.3, 0.2], pose[3:] + 0.7, 1], state)
            frame = _v2_obs(0, pose=pose)
            frame["observation/hil_action"] = label.astype(np.float32)
            frame["observation/hil_target_cartesian_position"] = human_target[:6]
            frame["observation/hil_gripper_target"] = np.array([human_target[6]])
            human_replay = env._absolute_intervention_action(frame, label)
            physical = eef_pose_error(human_target[:6], pose)
            np.testing.assert_allclose(np.r_[rotation.inv().apply(physical[:3]), rotation.inv().apply(physical[3:])] / env.action_scale,
                                       human_replay[:6], atol=2e-7)
            self.assertEqual(human_replay[6], -1)


if __name__ == "__main__":
    unittest.main()
