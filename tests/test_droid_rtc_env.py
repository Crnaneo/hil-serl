"""RTC protocol and actual-execution replay, without robot access."""

import json
import os
import queue
import socket
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
import websockets.sync.client

from experiments.demo.droid_env import DroidGripperPenaltyWrapper, pack_message, unpack_message
from experiments.demo.droid_rtc_env import (
    DroidRTCServerEnv, RTC_PROTOCOL, RTC_REFERENCE, RTC_REPLAY_SCHEMA, RTC_LEGACY_REPLAY_SCHEMA,
    RTC_INITIALIZATION_PROTOCOL, require_rtc_replay,
)
from test_droid_env import _Config, _free_port, _protocol_obs


class RTCConfig(_Config):
    HIL_SERL_TRANSLATION_DELTA_SCALE = .2
    HIL_SERL_ROTATION_DELTA_SCALE = .2
    DROID_TRANSLATION_DELTA_SCALE = .2
    DROID_ROTATION_DELTA_SCALE = .2
    RTC_CAMERA_MAPPING = {"exterior_0": "left_left", "exterior_1": "right_left", "wrist": "wrist_left"}


def request(pose=None, **fields):
    pose = np.zeros(6) if pose is None else np.asarray(pose, dtype=float)
    return {
        "message_type": "rtc_infer", "rtc_protocol": RTC_PROTOCOL, "delta_reference": RTC_REFERENCE,
        "episode_id": "episode", "control_epoch": 0, "request_id": "request", "obs_id": "obs0",
        "obs_step": 0, "plan_start_step": 4, "expected_delay_steps": 0, "latency_budget_steps": 3,
        "action_dt": .1, "chunk_size": 1, "future_plan": [], "obs_collected_time": 1.,
        "reference_pose": pose.copy(), "reference_gripper": .4,
        "execution_action_scale": np.full(6, .2), "allow_gripper": True,
        "observation": _protocol_obs("nested-session", pose, .4, 0), **fields,
    }


def transition(event_id="transition", *, source="HUMAN", before_pose=None, target=None, epoch=0, **fields):
    pose = np.zeros(6) if before_pose is None else np.asarray(before_pose, dtype=float)
    target = np.r_[pose, 1.] if target is None else np.asarray(target, dtype=float)
    delta = np.r_[target[:3] - pose[:3],
                  (Rotation.from_euler("xyz", target[3:6]) * Rotation.from_euler("xyz", pose[3:]).inv()).as_rotvec()]
    scale = np.asarray(fields.get("execution_action_scale", [.2] * 6), dtype=float)
    return {
        "type": "transition", "event_id": event_id, "episode_id": "episode", "control_epoch": epoch,
        "source": source, "command_id": f"command:{event_id}", "control_step": 4,
        "observation": _protocol_obs("s", pose, .4, 0), "obs_id": f"{event_id}:pre",
        "next_observation": _protocol_obs("s", pose + [.001, 0, 0, 0, 0, 0], .3, 1), "next_obs_id": f"{event_id}:post",
        "obs_collected_time": 1.4, "send_time": 1.41, "dt": .1,
        "submission_status": "rpc_returned", "pre_observation_valid": True,
        "action_label_kind": "commanded_not_measured", "sent_target": target,
        "post_sensor_check": {"protocol": "native_and_sdk_after_submit_v1", "valid": True},
        "learning_action": np.r_[delta / scale, -1. if target[-1] == 1 else 1.],
        "training_ready": False, "missing_outcome_fields": ["reward", "terminated", "truncated"], **fields,
        "execution_action_scale": scale,
    }


def initialization(episode_id="episode", scale=None):
    return {"message_type": "rtc_initialize", "rtc_protocol": RTC_PROTOCOL, "episode_id": episode_id,
            "execution_action_scale": np.full(6, .2) if scale is None else scale,
            "action_dt": .1, "chunk_size": 1, "policy_gripper_action_space": "signed_close_hold_open"}


def raw_observation(pose=None):
    return {
        "robot_state": {"cartesian_position": np.zeros(6) if pose is None else np.asarray(pose, dtype=float),
                        "gripper_position": .4, "joint_positions": np.zeros(7), "eef_control_version": 2},
        "force_torque": {"wrench": np.arange(6)},
        "image": {key: np.full((40, 64, 4), [20, 40, 80, 255], dtype=np.uint8)
                  for key in RTCConfig.RTC_CAMERA_MAPPING.values()}, "timestamp": {},
    }


class DroidRTCTest(unittest.TestCase):
    def env(self, live=False):
        config = RTCConfig()
        config.POLICY_SERVER_URL = f"ws://127.0.0.1:{_free_port()}"
        env = DroidRTCServerEnv(fake_env=not live, config=config)
        self.addCleanup(env.close)
        env._infer(request())
        env.reset()
        return env

    def test_single_action_echoes_identity_and_uses_signed_gripper(self):
        env = self.env()
        pose = np.r_[np.zeros(3), 0, 0, np.pi / 2]
        env.set_policy(lambda obs: (np.array([.2, 0, 0, 0, 0, 0, -1]), "v7"))
        result = env._infer(request(pose))
        self.assertEqual(result["start_step"], 4)
        self.assertEqual(result["policy_version"], "v7")
        self.assertEqual(result["episode_id"], "episode")
        self.assertNotIn("action_references", result)
        np.testing.assert_allclose(result["actions"], [[0, .2, 0, 0, 0, 0, -1]], atol=1e-7)
        metadata = json.loads(json.dumps(unpack_message(pack_message(env._server_metadata()))))
        self.assertEqual(metadata["supported_chunk_sizes"], [1])
        self.assertEqual(metadata["policy_gripper_action_space"], "signed_close_hold_open")

    def test_diagnostics_follow_executed_request_not_latest_inference(self):
        env = self.env()
        diagnostics = {"grasp_q_values": np.array([.6, .2, .1])}
        env.set_policy(lambda obs: (np.array([0, 0, 0, 0, 0, 0, -1]), "v7", diagnostics))
        env._infer(request())
        diagnostics["grasp_q_values"][:] = 9
        env._infer(request(request_id="later"))
        event = transition("executed", source="POLICY", request_id="request", terminated=True)
        env._feedback(event)
        info = env.step(np.zeros(7))[-1]
        np.testing.assert_allclose(info["policy_diagnostics"]["grasp_q_values"], [.6, .2, .1])
        self.assertEqual(info["request_id"], "request")
        self.assertEqual(info["command_id"], "command:executed")

    def test_initialization_and_inference_accept_droid_scale_instead_of_local_default(self):
        env = self.env()
        scale = np.array([.01] * 3 + [.06] * 3)
        ack = env._initialize(initialization("small-scale", scale))
        self.assertEqual(ack["status"], "initialized")
        self.assertEqual(ack["rtc_initialization_protocol"], RTC_INITIALIZATION_PROTOCOL)
        np.testing.assert_array_equal(ack["execution_action_scale"], scale)
        metadata = env._server_metadata()
        env.set_policy(lambda obs: (np.array([.5, 0, 0, .5, 0, 0, -1]), "dynamic"))
        result = env._infer(request(episode_id="small-scale", execution_action_scale=scale))
        np.testing.assert_array_equal(result["actions"], [[.5, 0, 0, .5, 0, 0, -1]])
        np.testing.assert_array_equal(env.action_scale, scale)
        self.assertEqual(env._server_metadata(), metadata)  # Handshake source bounds never drift.
        env._initialize(initialization("small-scale", scale))  # Idempotent retry.
        with self.assertRaisesRegex(ValueError, "changed within"):
            env._infer(request(episode_id="small-scale", execution_action_scale=np.full(6, .3)))

    def test_scale_must_be_positive_finite_and_group_isotropic(self):
        env = self.env()
        for scale in ([0] * 6, [-.1] * 6, [np.nan] * 6, [np.inf] * 6, [.1] * 5, [.1, .2, .1, .2, .2, .2]):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "execution_action_scale"):
                env._initialize(initialization("invalid-scale", scale))

    def test_policy_clips_normalized_components_without_multiplying_physical_scale(self):
        env = self.env()
        scale = [.001] * 3 + [.04] * 3
        env.set_policy(lambda obs: (np.array([2, -3, .5, -4, 5, -.2, -6]), "clipped"))
        result = env._infer(request(episode_id="tiny-scale", execution_action_scale=scale))
        np.testing.assert_allclose(result["actions"], [[1, -1, .5, -1, 1, -.2, -1]], atol=1e-7)

    def test_human_first_session_uses_initialized_scale_and_keeps_mapped_intent(self):
        env = DroidRTCServerEnv(fake_env=True, config=RTCConfig())
        self.addCleanup(env.close)
        scale = [.01] * 3 + [.06] * 3
        env._initialize(initialization("human-only", scale))
        env._feedback({"type": "observation", "event_id": "human-start", "episode_id": "human-only", "control_epoch": 0,
                       "obs_id": "start", "observation": _protocol_obs("s", np.zeros(6), .4, 0), "collected_time": 1.})
        env.reset()
        event = transition(episode_id="human-only", execution_action_scale=scale, target=[.005, 0, 0, 0, 0, 0, 1],
                           hil_action=[1.3, -1.4, .25, 0, 0, 0, -1])
        env._feedback(event)
        info = env.step(np.zeros(7))[-1]
        np.testing.assert_allclose(info["intervene_action"], [.5, 0, 0, 0, 0, 0, -1])
        np.testing.assert_array_equal(info["hil_action"], [1, -1, .25, 0, 0, 0, -1])
        np.testing.assert_array_equal(info["execution_action_scale"], scale)
        require_rtc_replay({"infos": info, "actions": info["intervene_action"]}, "dynamic demo", [.2] * 6)

    def test_execution_scale_and_source_reference_are_frozen_across_other_requests(self):
        env = self.env()
        scale = [.1] * 3 + [.05] * 3
        event = transition("source-reference", episode_id="old-scale", execution_action_scale=scale,
                           before_pose=[.03, 0, 0, 0, 0, 0], target=[.05, 0, 0, 0, 0, 0, 1],
                           action_reference_pose=np.zeros(6), learning_action=[.5, 0, 0, 0, 0, 0, -1])
        env._feedback(event)
        env._infer(request(episode_id="other-scale", execution_action_scale=[.4] * 6, obs_collected_time=5.))
        info = env.step(np.zeros(7))[-1]
        np.testing.assert_allclose(info["intervene_action"], [.2, 0, 0, 0, 0, 0, -1], atol=1e-7)
        np.testing.assert_array_equal(info["execution_action_scale"], scale)
        np.testing.assert_array_equal(info["learning_action"], [.5, 0, 0, 0, 0, 0, -1])

    def test_initialization_then_inference_on_one_websocket(self):
        env = self.env(live=True)
        scale = [.05] * 3 + [.15] * 3
        with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as connection:
            metadata = unpack_message(connection.recv(timeout=1))
            self.assertEqual(metadata["rtc_initialization_protocol"], RTC_INITIALIZATION_PROTOCOL)
            connection.send(pack_message(initialization("socket-scale", scale)))
            ack = unpack_message(connection.recv(timeout=1))
            self.assertEqual(ack["status"], "initialized")
            connection.send(pack_message(request(episode_id="socket-scale", execution_action_scale=scale)))
            self.assertEqual(unpack_message(connection.recv(timeout=1))["actions"].shape, (1, 7))

    def test_rejects_multi_action_or_nonempty_delay_and_mismatched_reference(self):
        env = self.env()
        cases = ({"chunk_size": 2}, {"chunk_size": True}, {"expected_delay_steps": 1},
                 {"plan_start_step": 0}, {"action_dt": .2}, {"execution_action_scale": [.075] * 6},
                 {"reference_pose": np.ones(6)}, {"reference_gripper": .8},
                 {"policy_gripper_action_space": "position"})
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                env._infer(request(**fields))

    def test_human_feedback_needs_no_inference_request_or_measured_motion(self):
        env = self.env()
        pose = [0, 0, 0, 0, 0, np.pi / 2]
        event = transition(before_pose=pose, target=[.02, 0, 0, 0, 0, np.pi / 2, 1])
        env._feedback(event)
        _, reward, done, _, info = env.step(np.ones(7))
        self.assertFalse(done)
        self.assertEqual(reward, 0)
        self.assertTrue(info["hil_action_valid"])
        np.testing.assert_allclose(info["intervene_action"], [0, -.1, 0, 0, 0, 0, -1], atol=3e-7)
        self.assertEqual(info["replay_schema"], RTC_REPLAY_SCHEMA)
        self.assertEqual(info["replay_observations"]["state"]["tcp_pose"][-1], np.float32(np.pi / 2))
        require_rtc_replay({"infos": info}, "new demo", env.action_scale)
        with self.assertRaisesRegex(ValueError, "newly recorded"):
            require_rtc_replay({"infos": {"replay_observation_delay_steps": 2}}, "old demo", env.action_scale)

    def decide(self, env, request_id, action, pose=None, **fields):
        """Run one inference; return the formatted observation the policy saw."""
        seen = []
        env.set_policy(lambda obs: (seen.append(obs), (np.asarray(action, dtype=float), "v"))[1])
        env._infer(request(pose, request_id=request_id, **fields))
        return seen[0]

    def test_policy_row_stores_the_sampled_action_at_its_inference_observation(self):
        env = self.env()
        seen = self.decide(env, "r1", [.3, 0, 0, 0, 0, 0, 0], pose=[.01, 0, 0, 0, 0, 0])
        event = transition(source="POLICY", before_pose=[.03, 0, 0, 0, 0, 0],
                           target=[.05, 0, 0, 0, 0, 0, 1], request_id="r1")
        event["learning_action"][-1] = 0  # Holding the closed endpoint while measured grip is .4.
        env._feedback(event)
        info = env.step(np.ones(7))[-1]
        # The executed command is kept for diagnostics only.
        np.testing.assert_allclose(info["executed_policy_action"], [.1, 0, 0, 0, 0, 0, 0], atol=1e-7)
        np.testing.assert_allclose(info["replay_action"], [.3, 0, 0, 0, 0, 0, 0], atol=1e-7)
        for key in ("tcp_pose", "tcp_vel", "gripper_pose"):
            np.testing.assert_array_equal(info["replay_observations"]["state"][key], seen["state"][key])
        np.testing.assert_array_equal(info["replay_observations"]["images"]["wrist"], seen["images"]["wrist"])
        self.assertEqual(info["replay_schema"], RTC_REPLAY_SCHEMA)
        self.assertEqual(info["replay_next_observation"], "pre_observation")  # No successor known.
        self.assertAlmostEqual(info["decision_to_send_s"], .41)
        self.assertNotIn("intervene_action", info)
        require_rtc_replay({"infos": info, "actions": info["replay_action"]}, "v2 policy row")

    def test_policy_row_without_its_inference_is_excluded(self):
        env = self.env()
        env._feedback(transition(source="POLICY", request_id="never-inferred"))
        self.assertTrue(env._transitions.empty())
        self.assertEqual(env._feedback_diagnostics()["exclusions"], {"missing_decision_observation": 1})

    def test_policy_row_waits_for_the_next_decision_observation(self):
        env = self.env()
        self.decide(env, "r1", [.2, 0, 0, 0, 0, 0, 0], pose=[.01, 0, 0, 0, 0, 0])
        second = self.decide(env, "r2", [-.2, 0, 0, 0, 0, 0, 0], pose=[.02, 0, 0, 0, 0, 0])
        env._feedback(transition("k1", source="POLICY", request_id="r1", next_command_id="command:k2"))
        self.assertTrue(env._transitions.empty())  # Successor decision not known yet.
        env._feedback(transition("k2", source="POLICY", request_id="r2"))
        obs, _, _, _, info = env.step(np.zeros(7))
        self.assertEqual(info["command_id"], "command:k1")
        self.assertEqual(info["replay_next_observation"], "decision")
        np.testing.assert_array_equal(obs["state"]["tcp_pose"], second["state"]["tcp_pose"])
        np.testing.assert_allclose(info["replay_action"], [.2, 0, 0, 0, 0, 0, 0], atol=1e-7)
        info = env.step(np.zeros(7))[-1]
        self.assertEqual(info["command_id"], "command:k2")
        np.testing.assert_allclose(info["replay_action"], [-.2, 0, 0, 0, 0, 0, 0], atol=1e-7)
        self.assertEqual(env._feedback_diagnostics()["decisions"]["next_decision"], 1)

    def test_policy_row_successor_fallbacks_and_pause(self):
        env = self.env()
        self.decide(env, "r1", [.2, 0, 0, 0, 0, 0, 0])
        # A HUMAN takeover chooses from its pre-observation: the row's own post-observation.
        env._feedback(transition("k1", source="POLICY", request_id="r1", next_command_id="command:h2"))
        env._feedback(transition("h2"))
        self.assertEqual(env.step(np.zeros(7))[-1]["replay_next_observation"], "pre_observation")
        self.assertEqual(env.step(np.zeros(7))[-1]["command_id"], "command:h2")
        # A lost successor event still releases the row.
        env._feedback(transition("k3", source="POLICY", request_id="r1", next_command_id="command:lost"))
        env._feedback(transition("h5"))
        self.assertEqual(env.step(np.zeros(7))[-1]["replay_next_observation"], "command_unseen")
        env.step(np.zeros(7))
        # Space/Shift (pause) drops a waiting row instead of pairing it across episodes.
        env._feedback(transition("k6", source="POLICY", request_id="r1", next_command_id="command:k7"))
        env.pause_policy()
        self.assertIsNone(env._pending_policy)
        # Even an incomplete successor command resolves the waiting row.
        env.reset()
        self.decide(env, "r8", [.2, 0, 0, 0, 0, 0, 0], obs_collected_time=2.)
        env._feedback(transition("k8", source="POLICY", request_id="r8", next_command_id="command:k9",
                                 send_time=2.1))
        env._feedback({"type": "transition_incomplete", "event_id": "k9", "episode_id": "episode",
                       "control_epoch": 0, "command_id": "command:k9", "source": "POLICY",
                       "request_id": "missing", "observation": None, "next_observation": None,
                       "reason": "no_post_command_observation"})
        self.assertEqual(env.step(np.zeros(7))[-1]["replay_next_observation"], "pre_observation")

    def test_policy_row_keeps_raw_action_when_the_wire_is_clipped(self):
        env = self.env()
        # Yawed 45 degrees: a saturated xy action rotates to 1.41 in base x and is clipped.
        self.decide(env, "r1", [1, 1, 0, 0, 0, 0, 0], pose=[0, 0, 0, 0, 0, np.pi / 4])
        stats = env._decision_diagnostics()
        self.assertEqual(stats["wire_clipped"], 1)
        self.assertGreater(stats["wire_clip_max"], .4)
        self.assertEqual(stats["tcp_vel_missing"], 1)
        env._feedback(transition(source="POLICY", request_id="r1", before_pose=[0, 0, 0, 0, 0, np.pi / 4],
                                 target=[.2, .2, 0, 0, 0, np.pi / 4, 1]))  # EEF-frame x is 1.41 at execution.
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["executed_action_outside_box"])
        np.testing.assert_array_equal(info["replay_action"], [1, 1, 0, 0, 0, 0, 0])

    def test_box_clipped_label_from_droid_pose_bounds_is_accepted_but_large_overflow_is_not(self):
        env = self.env()
        self.decide(env, "r1", [1, 0, 0, 0, 0, 1, 0])
        # DROID's Euler pitch clip stretched yaw to 1.01 x scale; it sent the box-clipped label.
        event = transition(source="POLICY", request_id="r1", target=[.2, 0, 0, 0, 0, .202, 1])
        event["learning_action"] = np.r_[1., 0, 0, 0, 0, 1., -1]
        env._feedback(event)
        info = env.step(np.zeros(7))[-1]
        np.testing.assert_array_equal(info["replay_action"], [1, 0, 0, 0, 0, 1, 0])
        self.assertEqual(env._decision_diagnostics()["label_box_clipped"], 1)
        # A target far outside the box (e.g. pose limits in degrees) is still a protocol error.
        env = self.env()
        self.decide(env, "r1", [0, 0, 0, 0, 0, -1, 0])
        event = transition(source="POLICY", request_id="r1", target=[0, 0, 0, 0, 0, 23. - 4 * np.pi, 1])
        event["learning_action"] = np.r_[0., 0, 0, 0, 0, -1., -1]
        with self.assertRaisesRegex(ValueError, "does not describe sent_target"):
            env._feedback(event)

    def test_policy_row_pulled_back_by_pose_bounds_is_dropped_not_fatal(self):
        # PC2 journal command ff630206e33941b5b88e5f42298a673d (2026-10-20 19:21):
        # pitch -0.119 was outside the console bound -0.087; the clip pulled the
        # target back so its x rotation reached 1.1143 while the label was -1.
        pose = [.4551956786370419, .03310229349419023, .3576607807049549,
                3.1367138763220432, -.11881505581549368, .7129296089396697]
        env = DroidRTCServerEnv(fake_env=True, config=RTCConfig())
        self.addCleanup(env.close)
        env._infer(request(pose=pose, execution_action_scale=[.05] * 6))
        env.reset()
        event = transition(
            source="POLICY", before_pose=pose, execution_action_scale=[.05] * 6,
            target=[.4905991627431058, .04324282053395654, .35583466221336485,
                    3.0902568445118366, -.087, .7280015944025637, 1.],
            action_reference_pose=pose,
            learning_action=[.7080696821212773, .20281054079532623, -.03652236983180068, -1.,
                             -.13167613578241819, .2059097206043095, -1.])
        env._feedback(event)
        self.assertIsNone(env._pending_policy)
        self.assertEqual(env._feedback_diagnostics()["exclusions"]["target_bound_clip_exceeds_action_box"], 1)
        self.assertIsNone(env._feedback_error)

    def test_classifier_images_survive_real_human_label_overflow_without_relaxing_replay(self):
        # PC2 journal command 7a1ee0c64405487b8eb9ea9771b0b92a (2026-10-20).
        # Source yaw/pitch clipping produces 1.12099 at the source observation,
        # while the executed EEF delta is within the normalized action box.
        pose = [.5507882014495211, -.12510464238562352, .21907135758606547,
                3.102500818314369, .12479373822460516, .8089502130169386]
        event = transition(
            "real-human-label-overflow", before_pose=pose,
            target=[.5163137398018848, -.16070974994258685, .21721540317325722,
                    3.1349802962876887, .087, .7829964840565395, 1.],
            execution_action_scale=[.05] * 6,
            action_reference_pose=[.5663137398018848, -.11070974994258684, .22136572996989612,
                                   3.088100029107472, .11991435144629281, .826646981207116],
            learning_action=[-1., -1., -.08300653593277807, 1., .21590982192724473,
                             -.9696063481272283, -1.],
        )
        for image_only in (False, True):
            with self.subTest(classifier_data_collection=image_only):
                env = DroidRTCServerEnv(fake_env=True, config=RTCConfig(),
                                        classifier_data_collection=image_only)
                self.addCleanup(env.close)
                env._infer(request(pose=pose, execution_action_scale=[.05] * 6))
                env.reset()
                if not image_only:
                    # Replay drops the row (never stores it) but the run continues.
                    env._feedback(event)
                    self.assertTrue(env._transitions.empty())
                    self.assertIsNone(env._feedback_error)
                    self.assertEqual(env._feedback_diagnostics()["exclusions"]
                                     ["target_bound_clip_exceeds_action_box"], 1)
                    continue
                env._feedback(event)
                obs, _, done, truncated, info = env.step(np.zeros(7))
                self.assertFalse(done or truncated)
                self.assertFalse(info["transition_valid"])
                self.assertTrue(info["classifier_observation_valid"])
                self.assertIn(event["event_id"], env._seen_events)
                self.assertTrue(env._transitions.empty())
                self.assertIsNone(env._feedback_error)
                self.assertTrue(env._policy_enabled)
                np.testing.assert_allclose(env.curr_cartesian_position[:3],
                                           np.asarray(pose[:3]) + [.001, 0, 0], atol=1e-7)

    def test_classifier_mode_still_rejects_missing_camera_reference(self):
        env = DroidRTCServerEnv(fake_env=True, config=RTCConfig(), classifier_data_collection=True)
        self.addCleanup(env.close)
        env._infer(request())
        event = transition("missing-classifier-image", obs_id="missing-image",
                           observation={"__obs_ref__": "missing-image"})
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            env._feedback(event)
        self.assertNotIn(event["event_id"], env._seen_events)

    def test_legacy_rtc_rows_are_accepted_only_for_human_commands(self):
        human = {"replay_schema": RTC_LEGACY_REPLAY_SCHEMA, "source": "HUMAN", "execution_action_scale": [.2] * 6}
        require_rtc_replay({"infos": human}, "v1 demo")
        with self.assertRaisesRegex(ValueError, "v1 RTC POLICY rows"):
            require_rtc_replay({"infos": {**human, "source": "POLICY"}}, "v1 buffer")

    def test_invalid_executions_and_unrepresentable_delayed_targets_never_enter_replay(self):
        env = self.env()
        cases = ({"source": "HOLD"}, {"submission_status": "preview_only"},
                 {"submission_status": "unknown"}, {"pre_observation_valid": False},
                 {"post_sensor_check": {}},
                 {"post_sensor_check": None},
                 {"post_sensor_check": {"protocol": "native_and_sdk_after_submit_v1", "valid": False}},
                 {"next_observation": None}, {"target": [1, 0, 0, 0, 0, 0, 1]})
        for i, fields in enumerate(cases):
            env._feedback(transition(str(i), **fields))
            self.assertTrue(env._transitions.empty())
        self.assertFalse(env.step(np.zeros(7))[-1]["transition_valid"])

    def test_duplicate_references_stale_epoch_and_sensor_only_hil_intent(self):
        env = self.env()
        env._feedback({"event_id": "intent", "type": "hil_intent", "episode_id": "episode", "control_epoch": 0,
                       "obs_id": "hil-sensor", "observation": {"robot_state": {"q": np.zeros(7)}}})
        event = transition()
        env._feedback(event)
        env._feedback(event)
        self.assertEqual(env._transitions.qsize(), 1)
        env.step(np.zeros(7))
        referred = transition("ref")
        referred.update(observation={"__obs_ref__": event["obs_id"]}, obs_id=event["obs_id"],
                        next_observation={"__obs_ref__": event["next_obs_id"]}, next_obs_id=event["next_obs_id"])
        env._feedback(referred)
        self.assertEqual(env._transitions.qsize(), 1)
        env._feedback({"event_id": "mode", "type": "mode", "episode_id": "episode", "control_epoch": 1})
        self.assertEqual(env._transitions.qsize(), 1)  # A mode switch keeps queued commands.
        env._feedback({"event_id": "late-mode", "type": "mode", "episode_id": "episode", "control_epoch": 0})
        self.assertEqual(env._feedback_diagnostics()["exclusions"], {"retired_episode_or_epoch": 1})
        self.assertEqual(env._identity, ("episode", 1))
        missing = transition("missing", epoch=1)
        missing["observation"] = {"__obs_ref__": "not-uploaded"}
        missing["obs_id"] = "not-uploaded"
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            env._feedback(missing)

    def test_late_transition_from_previous_epoch_is_kept_only_inside_the_actor_episode(self):
        # Live PC2 order at a HUMAN->RESUMING switch: execution(e0), mode(e1),
        # then e0's transition once the next command completes it.
        env = self.env()
        env._feedback({"event_id": "mode", "type": "mode", "episode_id": "episode", "control_epoch": 1})
        env._feedback(transition("late", epoch=0))
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["transition_valid"])
        self.assertEqual(info["command_id"], "command:late")
        self.assertEqual(env._identity, ("episode", 1))
        env.pause_policy()  # Space/Shift ended the actor episode.
        env._feedback(transition("late-after-end", epoch=0))
        env.reset()
        env._feedback(transition("late-before-start", epoch=0))  # send_time precedes reset.
        self.assertTrue(env._transitions.empty())
        diagnostic = env._feedback_diagnostics()
        self.assertEqual(diagnostic["late_epoch_transitions"], 3)
        self.assertEqual(diagnostic["exclusions"],
                         {"episode_paused_or_resetting": 1, "sent_before_episode_start": 1})

    def test_ingress_queue_overflow_is_not_acknowledged(self):
        env = self.env()
        env._transitions = queue.Queue(maxsize=1)
        env._feedback(transition("first"))
        with self.assertRaisesRegex(RuntimeError, "queue full"):
            env._feedback(transition("overflow"))
        self.assertNotIn("overflow", env._seen_events)

    def test_droid_recovery_keeps_the_episode_and_a_new_session_ends_it(self):
        # Live PC2 order for a cleared Franka reflex: the aborted command only
        # gets a transition_boundary, so no sample spans the fault.
        env = self.env()
        env._feedback(transition("before-fault"))
        env._feedback({"event_id": "recovery", "type": "recovery_boundary",
                       "episode_id": "episode", "control_epoch": 1})
        env._feedback({"event_id": "aborted", "type": "transition_boundary", "episode_id": "episode",
                       "control_epoch": 0, "command_id": "aborted", "reason": "robot_recovery"})
        env._feedback(transition("after-fault", epoch=1))
        for command in ("command:before-fault", "command:after-fault"):
            _, _, done, _, info = env.step(np.zeros(7))
            self.assertFalse(done)
            self.assertEqual(info["command_id"], command)
        self.assertEqual(env._feedback_diagnostics()["droid_recoveries"], 1)
        env._feedback(transition("new-session", episode_id="new-episode", epoch=0))
        _, _, done, _, info = env.step(np.zeros(7))
        self.assertTrue(done)
        self.assertEqual(info["termination_reason"], "droid_session_ended")
        env.reset()
        env._feedback(transition("retired", epoch=2))
        self.assertNotEqual(env._identity[0], "episode")

    def test_reset_pauses_policy_and_excludes_old_transitions(self):
        env = self.env()
        callback = Mock(return_value=(np.ones(7), "v1"))
        env.set_policy(callback)
        env.pause_policy()
        np.testing.assert_array_equal(env._infer(request())["actions"], np.zeros((1, 7)))
        callback.assert_not_called()
        env._feedback(transition())
        self.assertTrue(env._transitions.empty())
        env.reset()
        env._feedback(transition("before-reset", send_time=1.0))
        self.assertTrue(env._transitions.empty())
        self.assertEqual(env._feedback_diagnostics()["exclusions"],
                         {"episode_paused_or_resetting": 1, "sent_before_episode_start": 1})

    def test_actor_subscribes_only_to_consumed_feedback_and_reports_backlog(self):
        env = self.env()
        metadata = unpack_message(pack_message(env._server_metadata()))
        self.assertIn("transition", metadata["rtc_feedback_event_types"])
        self.assertNotIn("observation", metadata["rtc_feedback_event_types"])
        clock = Mock(side_effect=[100.2, 112.4])
        with unittest.mock.patch("experiments.demo.droid_rtc_env.time.monotonic", clock):
            env._feedback(transition("prompt", send_time=100.))
            self.assertAlmostEqual(env._feedback_diagnostics()["feedback_backlog_s"], 0)
            env._feedback(transition("late", send_time=101.))
        self.assertAlmostEqual(env._feedback_diagnostics()["feedback_backlog_s"], 11.2)

    def test_feedback_ack_does_not_wait_for_inference_or_close_its_socket(self):
        env = self.env(live=True)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def policy(obs):
            entered.set()
            self.assertTrue(release.wait(3))
            return np.zeros(7), "v1"
        env.set_policy(policy)
        with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as infer:
            unpack_message(infer.recv(timeout=1))
            infer.send(pack_message(request()))
            self.assertTrue(entered.wait(1))
            with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as feedback:
                unpack_message(feedback.recv(timeout=1))
                feedback.send(pack_message({"message_type": "rtc_feedback", "event": transition()}))
                self.assertEqual(unpack_message(feedback.recv(timeout=1))["status"], "accepted")
                self.assertFalse(release.is_set())
                release.set()
                self.assertEqual(unpack_message(infer.recv(timeout=1))["actions"].shape, (1, 7))

    def test_abrupt_feedback_disconnect_keeps_the_episode_and_reconnect_resumes(self):
        env = self.env(live=True)
        with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as inference:
            unpack_message(inference.recv(timeout=1))
            feedback = websockets.sync.client.connect(env.server_url, compression=None, max_size=None)
            unpack_message(feedback.recv(timeout=1))
            feedback.send(pack_message({"message_type": "rtc_feedback", "event": transition("before-disconnect")}))
            self.assertEqual(unpack_message(feedback.recv(timeout=1))["status"], "accepted")
            # Match DroidWebsocketClientPolicy.cancel_inference(), including
            # the missing WebSocket close frame seen on the real remote host.
            feedback.socket.shutdown(socket.SHUT_RDWR)
            feedback.socket.close()
            deadline = time.monotonic() + 2
            while env._feedback_diagnostics()["feedback_disconnects"] == 0 and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertEqual(env._feedback_diagnostics()["feedback_disconnects"], 1)
            _, _, done, _, info = env.step(np.zeros(7))
            self.assertFalse(done)
            self.assertEqual(info["command_id"], "command:before-disconnect")  # Not discarded.
            _, _, done, _, info = env.step(np.zeros(7))
            self.assertFalse(done)
            self.assertFalse(info["transition_valid"])
            self.assertIsNone(env._feedback_error)
            with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as reconnected:
                unpack_message(reconnected.recv(timeout=1))
                event = transition("after-reconnect", send_time=1.6, obs_collected_time=1.6)
                reconnected.send(pack_message({"message_type": "rtc_feedback", "event": event}))
                self.assertEqual(unpack_message(reconnected.recv(timeout=1))["status"], "accepted")
                self.assertTrue(env.step(np.zeros(7))[-1]["transition_valid"])
                inference.send(pack_message(request()))
                self.assertEqual(unpack_message(inference.recv(timeout=1))["actions"].shape, (1, 7))

    def test_malformed_feedback_still_fails_with_the_original_error(self):
        env = self.env(live=True)
        policy = Mock(return_value=(np.ones(7), "moving"))
        env.set_policy(policy)
        with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as feedback:
            unpack_message(feedback.recv(timeout=1))
            event = transition("bad-reference")
            event["observation"] = {"__obs_ref__": "different-frame"}
            feedback.send(pack_message({"message_type": "rtc_feedback", "event": event}))
            self.assertIn("reference does not match obs_id", feedback.recv(timeout=1))
            with env._cv:
                deadline = time.monotonic() + 2
                while env._feedback_error is None and time.monotonic() < deadline:
                    env._cv.wait(.05)
            with self.assertRaisesRegex(RuntimeError, "ValueError: RTC observation reference does not match obs_id"):
                env.step(np.zeros(7))
            self.assertFalse(env._policy_enabled)
            response = env._infer(request())
            self.assertEqual(response["policy_version"], "hold")
            np.testing.assert_array_equal(response["actions"], np.zeros((1, 7)))
            policy.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "RTC feedback ingress failed"):
                env.reset()

    def test_fatal_feedback_cancels_inflight_inference(self):
        env = self.env(live=True)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def policy(obs):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test inference timed out")
            return np.ones(7), "moving"
        env.set_policy(policy)
        with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as infer:
            infer.recv(timeout=1)
            infer.send(pack_message(request()))
            self.assertTrue(entered.wait(1))
            with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as feedback:
                feedback.recv(timeout=1)
                event = transition("bad-reference")
                event["observation"] = {"__obs_ref__": "different-frame"}
                feedback.send(pack_message({"message_type": "rtc_feedback", "event": event}))
                self.assertIn("reference does not match obs_id", feedback.recv(timeout=1))
                release.set()
                response = unpack_message(infer.recv(timeout=1))
                self.assertEqual(response["policy_version"], "hold")
                np.testing.assert_array_equal(response["actions"], np.zeros((1, 7)))

    def test_missing_cached_observation_requests_exact_retry_without_stopping_collection(self):
        env = self.env(live=True)
        with websockets.sync.client.connect(env.server_url, compression=None, max_size=None) as feedback:
            unpack_message(feedback.recv(timeout=1))
            full = transition("recoverable-cache-miss")
            missing = {**full, "observation": {"__obs_ref__": full["obs_id"]}}
            feedback.send(pack_message({"message_type": "rtc_feedback", "event": missing}))
            response = unpack_message(feedback.recv(timeout=1))
            self.assertEqual(response["status"], "observation_required")
            self.assertEqual(response["missing_observation_ids"], [full["obs_id"]])
            self.assertIsNone(env._feedback_error)
            self.assertNotIn(full["event_id"], env._seen_events)
            feedback.send(pack_message({"message_type": "rtc_feedback", "event": full}))
            ack = unpack_message(feedback.recv(timeout=1))
            self.assertEqual(ack["status"], "accepted")
            self.assertEqual(set(ack["observation_ids"]), {full["obs_id"], full["next_obs_id"]})
            self.assertTrue(env.step(np.zeros(7))[-1]["transition_valid"])
            feedback.send(pack_message({"message_type": "rtc_feedback", "event": full}))
            self.assertEqual(unpack_message(feedback.recv(timeout=1))["status"], "accepted")
            self.assertFalse(env.step(np.zeros(7))[-1]["transition_valid"])

    def test_gripper_penalty_charges_the_actual_command_once(self):
        base = self.env()
        env = DroidGripperPenaltyWrapper(base)
        env.reset()
        for i in range(2):
            base._feedback(transition(str(i)))
            self.assertEqual(env.step(np.zeros(7))[-1]["grasp_penalty"], -.02 if i == 0 else 0)

    def test_within_frame_sensor_check_v2_is_accepted_and_unknown_protocol_is_not(self):
        env = self.env()
        env._feedback(transition("v2", post_sensor_check={
            "protocol": "native_after_submit_sdk_within_frame_v2", "valid": True}))
        self.assertTrue(env.step(np.zeros(7))[-1]["transition_valid"])
        env._feedback(transition("unknown", post_sensor_check={"protocol": "something_else", "valid": True}))
        info = env.step(np.zeros(7))[-1]
        self.assertFalse(info["transition_valid"])
        self.assertEqual(info["rtc_feedback"]["exclusions"]["post_sensor_timestamps_unverified_or_stale"], 1)

    def test_human_repeat_of_current_gripper_target_is_labelled_stay(self):
        base = self.env()
        env = DroidGripperPenaltyWrapper(base)
        env.reset()
        self.assertEqual(env.commanded_state, 1)  # Open at reset.
        # DROID labels every HUMAN step with an absolute target: close, close, open.
        for event_id, target_gripper in (("close", 1.), ("hold-closed", 1.), ("open", 0.)):
            base._feedback(transition(event_id, target=[0, 0, 0, 0, 0, 0, target_gripper]))
        first, second, third = (env.step(np.zeros(7))[-1] for _ in range(3))
        self.assertEqual(first["intervene_action"][-1], -1)
        self.assertEqual(first["grasp_penalty"], -.02)
        self.assertNotIn("gripper_label_relabeled_stay", first)
        # Repeating the already-commanded close is the DQN's stay action, free.
        self.assertEqual(second["intervene_action"][-1], 0)
        self.assertTrue(second["gripper_label_relabeled_stay"])
        self.assertEqual(second["grasp_penalty"], 0)
        np.testing.assert_array_equal(second["intervene_action"][:6], first["intervene_action"][:6])
        # The base-frame label and executed diagnostics are untouched.
        self.assertEqual(second["executed_policy_action"][-1], -1)
        self.assertEqual(third["intervene_action"][-1], 1)
        self.assertEqual(third["grasp_penalty"], -.02)
        self.assertEqual(env.commanded_state, 1)

    def test_empty_actor_reports_feedback_exclusions_without_fabricating_samples(self):
        env = self.env()
        hold = transition("diagnostic-hold", source="HOLD")
        env._feedback(hold)
        env._feedback(hold)  # Retry must not inflate diagnostic counts.
        env._feedback(transition("diagnostic-stale-frame", pre_observation_valid=False))
        env._feedback(transition("diagnostic-outside", target=[.5, 0, 0, 0, 0, 0, 1]))
        info = env.step(np.zeros(7))[-1]
        self.assertFalse(info["transition_valid"])
        diagnostic = info["rtc_feedback"]
        self.assertEqual(diagnostic["events"]["transition"], 3)
        self.assertEqual(diagnostic["queued_samples"], 0)
        self.assertEqual(diagnostic["exclusions"], {
            "hold_or_non_motion_source": 1, "invalid_pre_observation": 1,
            "executed_target_outside_normalized_action_box": 1,
        })
        env._feedback(transition("diagnostic-valid"))
        self.assertTrue(env.step(np.zeros(7))[-1]["transition_valid"])

    @unittest.skipUnless(os.environ.get("DROID_INFRA_ROOT"), "Set DROID_INFRA_ROOT for actual PC2 client/codec")
    def test_actual_droid_client_codec_raw_images_and_feedback(self):
        sys.path.insert(0, os.environ["DROID_INFRA_ROOT"])
        self.addCleanup(sys.path.remove, os.environ["DROID_INFRA_ROOT"])
        from droid.evaluation.eef_actions import EEFActionContract
        from droid.evaluation.openpi_rollout import OpenPIJointPositionPolicy
        from droid.evaluation.rtc_protocol import EEFChunkCodec, require_rtc

        env = self.env(live=True)
        env.set_policy(lambda obs: (np.array([.1, 0, 0, 0, 0, 0, -1]), "v-real-codec"))
        client = OpenPIJointPositionPolicy("127.0.0.1", int(env.server_url.rsplit(":", 1)[1]), "test",
                                          "wrist", "left", "right", action_space="cartesian_velocity")
        self.addCleanup(client.close)
        require_rtc(client.metadata)
        scale = np.array([.05] * 3 + [.1] * 3)
        self.assertEqual(client.initialize_rtc(initialization("actual-client", scale))["status"], "initialized")
        raw = raw_observation()
        rng = np.random.default_rng(123)
        raw["image"] = {key: rng.integers(1, 256, size=(41, 67, 4), dtype=np.uint8)
                        for key in RTCConfig.RTC_CAMERA_MAPPING.values()}
        wire_request = request(episode_id="actual-client", execution_action_scale=scale, _raw_observation=raw)
        response = client.infer_rtc(wire_request)
        contract = EEFActionContract(client.metadata, require_hil=True)
        contract.configure_action_scale(scale[0], scale[3])
        targets = EEFChunkCodec(contract).decode(response, wire_request)
        np.testing.assert_allclose(targets[0]["target"], [.005, 0, 0, 0, 0, 0, 1], atol=1e-7)
        # Both inference and journal paths must see the same RGB/padded images.
        policy_obs = client.build_policy_obs(raw)
        replay_wire = env._wire_observation(raw)
        for wire_key in env.camera_mapping.values():
            np.testing.assert_array_equal(policy_obs[wire_key], replay_wire[wire_key])
        event = transition(episode_id="actual-client", execution_action_scale=scale,
                           observation=raw, next_observation=raw_observation([.001, 0, 0, 0, 0, 0]))
        client.upload_rtc_event({"message_type": "rtc_feedback", "event": event})
        self.assertTrue(env.step(np.zeros(7))[-1]["hil_action_valid"])
        # The client now knows these observation IDs. Simulate receiver eviction:
        # its reference attempt must retry the original exact data automatically.
        with env._cv:
            env._observations.clear()
        event2 = {**event, "event_id": "after-eviction", "command_id": "after-eviction-command"}
        client.upload_rtc_event({"message_type": "rtc_feedback", "event": event2})
        self.assertEqual(env.step(np.zeros(7))[-1]["command_id"], "after-eviction-command")
        self.assertIsNone(env._feedback_error)
        # The second connection did not replace the inference connection.
        self.assertEqual(client.infer_rtc(wire_request)["policy_version"], "v-real-codec")

    @unittest.skipUnless(os.environ.get("DROID_INFRA_ROOT"), "Set DROID_INFRA_ROOT for actual Worker feedback")
    def test_actual_worker_pairs_consecutive_policy_commands_by_decision(self):
        sys.path.insert(0, os.environ["DROID_INFRA_ROOT"])
        self.addCleanup(sys.path.remove, os.environ["DROID_INFRA_ROOT"])
        from droid.evaluation.eef_actions import EEFActionContract
        from droid.evaluation.rtc_control import RTCSession, RTCWorker
        from droid.evaluation.rtc_protocol import RTCConfig as ClientConfig

        env = self.env()
        now, events = [10.], []
        scale = np.array([.05] * 3 + [.1] * 3)
        env._initialize(initialization("worker-pair", scale))
        def emit(event):
            event = {"event_id": str(len(events)), "execution_action_scale": scale, **event}
            events.append(event)
            env._feedback(event)
        session = RTCSession(ClientConfig(enabled=True, chunk_size=1, x=0), emit, clock=lambda: now[0],
                             episode_id="worker-pair")
        contract = EEFActionContract(env._server_metadata(), require_hil=True)
        contract.configure_action_scale(scale[0], scale[3])
        robot = SimpleNamespace(step_eef=Mock(side_effect=lambda *a, **kw: {"control_timing": {
            "action_command_sequence": 7, "native_submit_end_perf_counter_ns": int(now[0] * 1e9)}}),
            _robot=SimpleNamespace(hold_position=Mock(return_value=True)))
        worker = RTCWorker(session, robot, contract)
        def observation(pose):
            obs = raw_observation(pose)
            obs["robot_state"].update(native_applied_sequence=7, native_sample_monotonic_ns=int(now[0] * 1e9))
            obs["timestamp"] = {"robot_state": {"read_start": int(now[0] * 1000),
                "read_start_monotonic_ns": int(now[0] * 1e9)}}
            obs["camera_timestamp_ns"] = {key.rsplit("_", 1)[0]: int((now[0] - .01) * 1e9)
                                         for key in obs["image"]}
            return obs
        seen, actions = [], [np.array([.1, 0, 0, 0, 0, 0, -1]), np.array([-.1, 0, 0, 0, 0, 0, -1])]
        def decide(pose):
            envelope = session.request_snapshot(contract, True)
            envelope["observation"] = _protocol_obs("s", pose, .4, 0)
            session.merge(envelope, worker.codec.decode(env._infer(envelope), envelope))
        session.publish_observation(observation(np.zeros(6)), now[0])
        env.reset()
        env.set_policy(lambda obs: (seen.append(obs), (actions[len(seen) - 1], "pair"))[1])
        decide(np.zeros(6))
        now[0] = 10.1
        worker.submit(session.select(), session.publish_observation(observation([.002, 0, 0, 0, 0, 0]), now[0]))
        decide([.002, 0, 0, 0, 0, 0])
        now[0] = 10.2
        # Submitting the second command completes the first, naming it as next_command_id.
        worker.submit(session.select(), session.publish_observation(observation([.004, 0, 0, 0, 0, 0]), now[0]))
        self.assertEqual(events[-2]["type"], "transition")
        self.assertTrue(env._transitions.empty())  # First row waits for its successor's decision.
        now[0] = 10.3
        worker.complete_previous(session.publish_observation(observation([.006, 0, 0, 0, 0, 0]), now[0]))
        obs, _, _, _, info = env.step(np.zeros(7))
        self.assertTrue(info["transition_valid"], info)
        self.assertEqual(info["replay_next_observation"], "decision")
        np.testing.assert_allclose(info["replay_action"], actions[0], atol=1e-7)
        np.testing.assert_array_equal(info["replay_observations"]["state"]["tcp_pose"], seen[0]["state"]["tcp_pose"])
        np.testing.assert_array_equal(obs["state"]["tcp_pose"], seen[1]["state"]["tcp_pose"])
        info = env.step(np.zeros(7))[-1]
        self.assertEqual(info["replay_next_observation"], "pre_observation")
        np.testing.assert_allclose(info["replay_action"], actions[1], atol=1e-7)

    @unittest.skipUnless(os.environ.get("DROID_INFRA_ROOT"), "Set DROID_INFRA_ROOT for actual Worker feedback")
    def test_actual_worker_feedback_round_trip_policy_and_human(self):
        sys.path.insert(0, os.environ["DROID_INFRA_ROOT"])
        self.addCleanup(sys.path.remove, os.environ["DROID_INFRA_ROOT"])
        from droid.evaluation.eef_actions import EEFActionContract
        from droid.evaluation.rtc_control import RTCSession, RTCWorker
        from droid.evaluation.rtc_protocol import RTCConfig as ClientConfig

        env = self.env()
        now, events = [10.], []
        scale = np.array([.05] * 3 + [.1] * 3)
        env._initialize(initialization("worker-scale", scale))
        def emit(event):
            event = {"event_id": str(len(events)), "execution_action_scale": scale, **event}
            events.append(event)
            env._feedback(event)
        session = RTCSession(ClientConfig(enabled=True, chunk_size=1, x=0), emit, clock=lambda: now[0], episode_id="worker-scale")
        contract = EEFActionContract(env._server_metadata(), require_hil=True)
        contract.configure_action_scale(scale[0], scale[3])
        robot = SimpleNamespace(step_eef=Mock(side_effect=lambda *a, **kw: {"control_timing": {
            "action_command_sequence": 7, "native_submit_end_perf_counter_ns": int(now[0] * 1e9)}}),
            _robot=SimpleNamespace(hold_position=Mock(return_value=True)))
        worker = RTCWorker(session, robot, contract)
        def post_observation(pose=None):
            obs = raw_observation(pose)
            obs["robot_state"].update(native_applied_sequence=7, native_sample_monotonic_ns=int(now[0] * 1e9))
            obs["timestamp"] = {"robot_state": {"read_start": int(now[0] * 1000),
                "read_start_monotonic_ns": int(now[0] * 1e9)}}
            obs["camera_timestamp_ns"] = {key.rsplit("_", 1)[0]: int((now[0] - .01) * 1e9)
                                         for key in obs["image"]}
            return obs
        before = session.publish_observation(raw_observation(), now[0])
        env.reset()
        env.set_policy(lambda obs: (np.array([.1, 0, 0, 0, 0, 0, -1]), "actual-worker"))
        envelope = session.request_snapshot(contract, True)
        envelope["observation"] = _protocol_obs("s", np.zeros(6), .4, 0)
        response = env._infer(envelope)
        targets = worker.codec.decode(response, envelope)
        session.merge(envelope, targets)
        now[0] = 10.1
        before = session.publish_observation(raw_observation([.002, 0, 0, 0, 0, 0]), now[0])
        selected = session.select()
        self.assertEqual(selected["source"], "POLICY")
        executed = worker.submit(selected, before)
        self.assertEqual(executed["learning_action"][-1], -1)
        now[0] = 10.2
        after = session.publish_observation(post_observation([.003, 0, 0, 0, 0, 0]), now[0])
        worker.complete_previous(after)
        self.assertTrue(events[-1]["post_sensor_check"]["valid"], events[-1]["post_sensor_check"])
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["transition_valid"])
        np.testing.assert_allclose(info["executed_policy_action"], [.06, 0, 0, 0, 0, 0, -1], atol=1e-7)
        np.testing.assert_allclose(info["replay_action"], [.1, 0, 0, 0, 0, 0, -1], atol=1e-7)
        self.assertAlmostEqual(info["decision_to_send_s"], .1)
        np.testing.assert_array_equal(info["execution_action_scale"], scale)

        session.change_mode(True)
        now[0] = 10.3
        before = session.publish_observation(raw_observation(), now[0])
        # Consume the authority boundary HOLD, then submit a real HUMAN command.
        worker.submit(session.select(), before)
        now[0] = 10.4
        before = session.publish_observation(raw_observation(), now[0])
        session.publish_hil(before["obs"], np.zeros(7), np.array([.01, 0, 0, 0, 0, 0, 0]), {}, session.epoch)
        worker.submit(session.select(), before)
        now[0] = 10.5
        after = session.publish_observation(post_observation(), now[0])
        worker.complete_previous(after)
        self.assertTrue(events[-1]["post_sensor_check"]["valid"], events[-1]["post_sensor_check"])
        info = env.step(np.zeros(7))[-1]
        self.assertTrue(info["hil_action_valid"])
        np.testing.assert_allclose(info["intervene_action"], [.2, 0, 0, 0, 0, 0, 1], atol=1e-7)
