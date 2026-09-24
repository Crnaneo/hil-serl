"""Contract tests for fixed obs_t targets and same-step replay labels."""

import os
import queue
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.demo.droid_env import (
    EEF_CONTROL_PROTOCOL,
    DroidPolicyServerEnv,
    DroidGripperPenaltyWrapper,
    _ConnectionClosed,
    _PolicyRequest,
    pack_message,
    unpack_message,
)
from test_droid_env import _Config, _protocol_obs

DROID_ACTION_SCALE = np.array([0.075] * 3 + [0.15] * 3, dtype=np.float64)


def _v2_obs(step=0, *, session="s", pose=None, delta=None, valid=True,
            gripper=0.4, gripper_target=None, execute=True, gripper_enabled=True):
    pose = np.zeros(6) if pose is None else np.asarray(pose, dtype=np.float64)
    delta = np.zeros(6) if delta is None else np.asarray(delta, dtype=np.float64)
    target = np.concatenate([
        pose[:3] + delta[:3],
        (Rotation.from_rotvec(delta[3:]) * Rotation.from_euler("xyz", pose[3:])).as_euler("xyz"),
    ])
    obs = _protocol_obs(
        session, pose, gripper, 0,
        hil_action=delta / DROID_ACTION_SCALE,
        hil_action_valid=valid,
    )
    obs.update({
        "eef_control_protocol": EEF_CONTROL_PROTOCOL,
        "observation/action_step": np.array([step], dtype=np.int64),
        "observation/eef_reference_cartesian_position": pose.copy(),
        "observation/hil_target_cartesian_position": target,
        "observation/hil_gripper_target": np.array([
            gripper if gripper_target is None else gripper_target
        ], dtype=np.float32),
        "observation/action_will_execute": np.array([execute], dtype=np.bool_),
        "observation/gripper_action_enabled": np.array([gripper_enabled], dtype=np.bool_),
    })
    return obs


class DroidAbsoluteProtocolTest(unittest.TestCase):
    def _env(self, *frames, gripper_penalty=False):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        self.addCleanup(env.close)
        requests = []
        for frame in frames:
            request = _PolicyRequest(1, frame["session_id"], frame, queue.Queue(), time.perf_counter())
            env._events.put(request)
            requests.append(request)
        if gripper_penalty:
            env = DroidGripperPenaltyWrapper(env)
        env.reset()
        return env, requests

    def test_gripper_penalty_uses_frozen_executed_policy_action(self):
        env, _ = self._env(
            _v2_obs(0, valid=False, gripper_enabled=False),
            _v2_obs(1, valid=False), _v2_obs(2, valid=False),
            gripper_penalty=True,
        )
        self.assertEqual(env.commanded_state, 1)  # Start open.
        frozen_info = env.step([0, 0, 0, 0, 0, 0, -1])[-1]
        self.assertEqual(frozen_info["executed_policy_action"][6], 0)
        self.assertEqual(frozen_info["grasp_penalty"], 0)
        self.assertEqual(env.commanded_state, 1)
        # The first actual close must still be charged once, proving the
        # discarded raw close did not mutate the tracker during freeze.
        close_info = env.step([0, 0, 0, 0, 0, 0, -1])[-1]
        self.assertEqual(close_info["grasp_penalty"], -0.02)
        self.assertEqual(env.commanded_state, -1)

    def test_gripper_penalty_hil_overrides_executed_and_raw_policy_action(self):
        env, _ = self._env(
            _v2_obs(0, gripper_target=1), _v2_obs(1), gripper_penalty=True,
        )
        info = env.step([0, 0, 0, 0, 0, 0, 1])[-1]
        self.assertEqual(info["executed_policy_action"][6], 1)
        self.assertEqual(info["intervene_action"][6], -1)
        self.assertEqual(info["grasp_penalty"], -0.02)
        self.assertEqual(env.commanded_state, -1)

    def test_gripper_penalty_invalid_transition_does_not_change_tracker(self):
        for reason in ("preview", "gap"):
            with self.subTest(reason=reason):
                first = _v2_obs(0, valid=False, execute=reason != "preview")
                next_step = 2 if reason == "gap" else 1
                env, _ = self._env(
                    first, _v2_obs(next_step, valid=False),
                    _v2_obs(next_step + 1, valid=False), gripper_penalty=True,
                )
                invalid_info = env.step([0, 0, 0, 0, 0, 0, -1])[-1]
                self.assertFalse(invalid_info["transition_valid"])
                self.assertEqual(invalid_info["grasp_penalty"], 0)
                self.assertEqual(env.commanded_state, 1)
                valid_info = env.step([0, 0, 0, 0, 0, 0, -1])[-1]
                self.assertTrue(valid_info["transition_valid"])
                self.assertEqual(valid_info["grasp_penalty"], -0.02)
                self.assertEqual(env.commanded_state, -1)

    def test_gripper_penalty_disconnect_does_not_change_tracker(self):
        env, _ = self._env(_v2_obs(0, valid=False), gripper_penalty=True)
        env.unwrapped._events.put(_ConnectionClosed(1))
        _, _, done, _, info = env.step([0, 0, 0, 0, 0, 0, -1])
        self.assertTrue(done)
        self.assertFalse(info["transition_valid"])
        self.assertEqual(info["grasp_penalty"], 0)
        self.assertEqual(env.commanded_state, 1)

    def test_metadata_advertises_json_safe_ranges_and_gripper_semantics(self):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        metadata = unpack_message(pack_message(env._server_metadata()))
        self.assertEqual(metadata["eef_control_protocol"], EEF_CONTROL_PROTOCOL)
        self.assertEqual(metadata["eef_target_limit_mode"], "unbounded")
        self.assertEqual(metadata["replay_observation_delay_steps"], 1)
        np.testing.assert_array_equal(metadata["policy_eef_delta_scale"], [0.01] * 3 + [0.06] * 3)
        self.assertEqual(metadata["hil_gripper_action_space"], "discrete_open_close_hold")
        self.assertEqual(metadata["hil_gripper_deadband"], 0.01)

    def test_label_is_frozen_at_current_obs_even_without_measured_motion(self):
        pose = [0.1, 0.2, 0.3, 0, 0, np.pi / 2]
        delta = [0.004, 0.002, 0.001, 0.012, 0.024, 0.006]
        current = _v2_obs(0, pose=pose, delta=delta)
        following = _v2_obs(1, pose=pose, delta=-np.asarray(delta), valid=False)
        env, _ = self._env(current, following)
        _, _, done, _, info = env.step(np.zeros(7))
        self.assertFalse(done)
        self.assertTrue(info["transition_valid"])
        self.assertEqual((info["action_step"], info["next_action_step"]), (0, 1))
        np.testing.assert_allclose(info["intervene_action"], [0.2, -0.4, 0.1, 0.4, -0.2, 0.1, 0], atol=1e-6)
        np.testing.assert_array_equal(info["hil_action"], current["observation/hil_action"])

    def test_zero_entry_command_remains_valid_despite_motion_in_next_obs(self):
        env, _ = self._env(_v2_obs(0), _v2_obs(1, pose=np.ones(6), gripper=0.9))
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["transition_valid"])
        self.assertTrue(info["hil_action_valid"])
        np.testing.assert_array_equal(info["intervene_action"], np.zeros(7))

    def test_gripper_uses_requested_target_when_measured_motion_is_opposite(self):
        for target, next_measured, expected in ((0.0, 0.8, 1), (1.0, 0.2, -1), (0.4, 0.9, 0)):
            with self.subTest(target=target):
                env, _ = self._env(_v2_obs(0, gripper_target=target), _v2_obs(1, gripper=next_measured))
                info = env.step(np.zeros(7))[-1]
                self.assertEqual(info["intervene_action"][6], expected)
                self.assertAlmostEqual(float(info["hil_gripper_target"][0]), target)

    def test_target_round_trip_preserves_rotation_vector_and_original_eef_frame(self):
        env = DroidPolicyServerEnv(fake_env=True, config=_Config())
        rng = np.random.default_rng(31)
        for _ in range(40):
            pose = np.concatenate([rng.uniform(-0.5, 0.5, 3), Rotation.random(random_state=rng).as_euler("xyz")])
            normalized = rng.uniform(-0.95, 0.95, 6)
            rotation = Rotation.from_euler("xyz", pose[3:])
            physical = normalized * env.action_scale
            base = np.concatenate([rotation.apply(physical[:3]), rotation.apply(physical[3:])])
            frame = _v2_obs(pose=pose, delta=base, gripper_target=1)
            decoded = unpack_message(pack_message(frame))
            label, valid = env._hil_action_label(decoded)
            self.assertTrue(valid)
            action = env._absolute_intervention_action(decoded, label)
            np.testing.assert_allclose(action[:6], normalized, atol=2e-7)
            env._current_protocol_obs = decoded
            env.eef_control_protocol = EEF_CONTROL_PROTOCOL
            env._construct_obs(decoded)
            wire, _ = env._wire_action(action)
            np.testing.assert_allclose(wire[:6] * env.droid_action_scale, base, atol=1e-8)
            self.assertEqual(wire[6], 1)

    def test_exact_reference_preserved_separately_from_float32_model_pose(self):
        pose = np.array([0.314159265, -0.123456789, 0.61593241, 1.123456789, -0.231456789, 2.412312345])
        env, _ = self._env(_v2_obs(pose=pose))
        np.testing.assert_array_equal(env.curr_cartesian_position, pose)
        self.assertEqual(env._current_obs["state"]["tcp_pose"].dtype, np.float32)

    def test_invalid_target_labels_raise_before_any_reply(self):
        cases = {
            "target mismatch": lambda obs: obs["observation/hil_target_cartesian_position"].__setitem__(0, 0.001),
            "not representable gripper": lambda obs: obs.__setitem__("observation/hil_gripper_target", np.array([0.7])),
            "missing target": lambda obs: obs.pop("observation/hil_target_cartesian_position"),
            "missing gripper": lambda obs: obs.pop("observation/hil_gripper_target"),
            "missing label": lambda obs: (obs.pop("observation/hil_action"), obs.pop("observation/hil_action_valid")),
            "missing execution flag": lambda obs: obs.pop("observation/action_will_execute"),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                obs = _v2_obs()
                mutate(obs)
                env, requests = self._env(obs)
                with self.assertRaises((ValueError, KeyError)):
                    env.step(np.zeros(7))
                self.assertTrue(requests[0].response.empty())

    def test_out_of_range_command_is_rejected_instead_of_relabelled_by_clipping(self):
        env, requests = self._env(_v2_obs(delta=[0.02, 0, 0, 0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "policy EEF action range"):
            env.step(np.zeros(7))
        self.assertTrue(requests[0].response.empty())

    def test_rounded_unit_boundary_is_accepted(self):
        env, _ = self._env(_v2_obs(delta=[0.0100000001, 0, 0, 0.0600000001, 0, 0]), _v2_obs(1))
        action = env.step(np.zeros(7))[-1]["intervene_action"]
        np.testing.assert_array_equal(action, [1, 0, 0, 1, 0, 0, 0])

    def test_policy_step_ignores_next_hil_label(self):
        env, _ = self._env(_v2_obs(0, valid=False), _v2_obs(1, delta=[0.005, 0, 0, 0, 0, 0]))
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["transition_valid"])
        self.assertFalse(info["hil_action_valid"])
        self.assertNotIn("intervene_action", info)

    def test_nonconsecutive_steps_are_dropped_for_policy_and_hil(self):
        for valid in (False, True):
            for next_step in (0, 3):
                with self.subTest(hil=valid, next_step=next_step):
                    env, _ = self._env(_v2_obs(0, valid=valid), _v2_obs(next_step))
                    info = env.step(np.zeros(7))[-1]
                    self.assertFalse(info["transition_valid"])
                    self.assertEqual(info["transition_invalid_reason"], "nonconsecutive_action_step")
                    self.assertNotIn("intervene_action", info)

    def test_missing_next_step_is_not_paired(self):
        following = _v2_obs(1)
        following.pop("observation/action_step")
        env, _ = self._env(_v2_obs(0), following)
        info = env.step(np.zeros(7))[-1]
        self.assertFalse(info["transition_valid"])
        self.assertEqual(info["transition_invalid_reason"], "nonconsecutive_action_step")

    def test_gap_does_not_shift_later_valid_actions(self):
        frames = [_v2_obs(0), _v2_obs(3, delta=[0.004, 0, 0, 0, 0, 0]), _v2_obs(4)]
        env, _ = self._env(*frames)
        self.assertFalse(env.step(np.zeros(7))[-1]["transition_valid"])
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["transition_valid"])
        self.assertEqual(info["action_step"], 3)
        self.assertAlmostEqual(info["intervene_action"][0], 0.4)

    def test_session_boundary_discards_transition_and_restarts_from_new_request(self):
        env, _ = self._env(_v2_obs(0), _v2_obs(0, session="new"))
        _, _, done, _, info = env.step(np.zeros(7))
        self.assertTrue(done)
        self.assertFalse(info["transition_valid"])
        self.assertNotIn("intervene_action", info)
        self.assertEqual(env.reset()[1]["session_id"], "new")

    def test_disconnect_cannot_store_last_label_without_next_obs(self):
        env, _ = self._env(_v2_obs(0))
        env._events.put(_ConnectionClosed(1))
        _, _, done, _, info = env.step(np.zeros(7))
        self.assertTrue(done)
        self.assertFalse(info["transition_valid"])

    def test_protocol_switch_is_not_a_valid_transition(self):
        env, _ = self._env(_v2_obs(0), _protocol_obs("s", np.zeros(6), 0.4, 0))
        info = env.step(np.zeros(7))[-1]
        self.assertFalse(info["transition_valid"])
        self.assertEqual(info["transition_invalid_reason"], "eef_control_protocol_changed")

    def test_action_step_requires_nonnegative_int64_compatible_vector(self):
        for step in (np.array([-1]), np.array([0.0]), np.array([True]), np.array(0), np.array([0, 1])):
            with self.subTest(step=step):
                obs = _v2_obs()
                obs["observation/action_step"] = step
                with self.assertRaisesRegex(ValueError, "action_step"):
                    self._env(obs)

    def test_new_protocol_rejects_legacy_extra_delay(self):
        with patch.dict(os.environ, {"HIL_ALIGN_ACTION_DELAY": "1"}):
            with self.assertRaisesRegex(ValueError, "HIL_ALIGN_ACTION_DELAY=1"):
                self._env(_v2_obs())

    def test_preview_never_enters_replay(self):
        for hil in (False, True):
            with self.subTest(hil=hil):
                env, _ = self._env(_v2_obs(0, valid=hil, execute=False), _v2_obs(1))
                info = env.step(np.zeros(7))[-1]
                self.assertFalse(info["transition_valid"])
                self.assertEqual(info["transition_invalid_reason"], "preview_only")
                self.assertNotIn("intervene_action", info)

    def test_frozen_policy_gripper_is_labelled_hold_and_sends_measured_target(self):
        env, requests = self._env(_v2_obs(0, valid=False, gripper_enabled=False), _v2_obs(1))
        info = env.step([0, 0, 0, 0, 0, 0, -1])[-1]
        self.assertEqual(info["executed_policy_action"][6], 0)
        self.assertAlmostEqual(float(requests[0].response.get()["actions"][0, 6]), 0.4)

    def test_frozen_hil_gripper_cannot_report_close(self):
        env, requests = self._env(_v2_obs(0, gripper_target=1, gripper_enabled=False))
        with self.assertRaisesRegex(ValueError, "disabled gripper"):
            env.step(np.zeros(7))
        self.assertTrue(requests[0].response.empty())


if __name__ == "__main__":
    unittest.main()
