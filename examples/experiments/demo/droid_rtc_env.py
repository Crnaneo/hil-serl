"""DROID RTC H=1 serving and actual-command feedback for the pixel actor.

Inference is independent of Gym stepping. Gym consumes executed-command events,
including HUMAN commands for which DROID never makes an inference request.
"""

from collections import Counter, OrderedDict, deque
import copy
import queue
import threading
import time

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from websockets.exceptions import ConnectionClosed

from experiments.demo.droid_env import (
    DroidPolicyServerEnv, EEF_CONTROL_PROTOCOL, pack_message, unpack_message,
)


RTC_PROTOCOL = "droid_rtc_observation_reference_v1"
RTC_REFERENCE = "chunk_observation_v1"
RTC_FEEDBACK_PROTOCOL = "droid_rtc_events_v1"
RTC_INITIALIZATION_PROTOCOL = "droid_rtc_initialize_v1"
# v2: POLICY rows store the policy's own (inference observation, sampled action,
# next decision observation), as synchronous HIL-SERL does. HUMAN rows keep v1's
# (pre-observation, executed command, next pre-observation) meaning.
RTC_REPLAY_SCHEMA = "rtc_decision_command_v2"
RTC_LEGACY_REPLAY_SCHEMA = "rtc_executed_command_v1"
RTC_DECISION_CACHE_SIZE = 64
# PC2 post-observation sensor checks accepted for replay. v2 (2026-10-20)
# tolerates a camera frame up to one frame period before the submit; v1 rows
# (strictly after submit) are still valid.
RTC_REPLAY_SENSOR_CHECK = "native_after_submit_sdk_within_frame_v2"
RTC_ACCEPTED_SENSOR_CHECKS = ("native_and_sdk_after_submit_v1", RTC_REPLAY_SENSOR_CHECK)
# Largest |sent_target delta| / scale accepted when DROID's Euler pose bounds
# made it box-clip the learning_action (seen up to 1.018 on 2026-10-20).
RTC_LABEL_BOX_OVERFLOW_TOLERANCE = 1.05
# Beyond the tolerance, a consistently labelled row is dropped (the pose was
# already outside the console's Euler bounds and the clip pulled the target
# back). Past this cap the target cannot come from such a clip (e.g. limits
# entered in degrees), so it stays a protocol error.
RTC_LABEL_BOUND_PULLBACK_LIMIT = 3.0
# Events the actor consumes. DROID still journals every event locally. Its
# feedback socket is serial and acknowledged; uploading 40 Hz observations and
# inference diagnostics saturates it, its bounded queue then skips events, and
# the rest arrive seconds late (after Space/reset, so they are excluded).
RTC_FEEDBACK_EVENT_TYPES = ("transition", "transition_incomplete", "transition_boundary",
                            "recovery_boundary", "robot_reset", "mode")
RTC_FEEDBACK_BACKLOG_WARNING_S = 1.


class RTCObservationRequired(ValueError):
    """A transport cache miss can be repaired by resending this exact frame."""

    def __init__(self, obs_id):
        super().__init__(f"Unresolved RTC observation reference: {obs_id!r}")
        self.obs_id = obs_id


def execution_action_scale(value):
    """DROID declares isotropic xyz/rotation scales, in metres/radians."""
    scale = np.asarray(value, dtype=np.float64)
    if (scale.shape != (6,) or not np.isfinite(scale).all() or np.any(scale <= 0)
            or not np.all(scale[:3] == scale[0]) or not np.all(scale[3:] == scale[3])):
        raise ValueError("execution_action_scale must be finite positive [st, st, st, sr, sr, sr]")
    return scale.copy()


def require_rtc_replay(transition, source, action_scale=None):
    """Validate the stored normalization, never the learner's fallback config."""

    info = transition.get("infos") or {}
    schema = info.get("replay_schema")
    if schema == RTC_LEGACY_REPLAY_SCHEMA and info.get("source") != "HUMAN":
        raise ValueError(f"{source}: v1 RTC POLICY rows are labelled at the execution observation; "
                         "newly recorded decision-command data is required")
    if schema not in (RTC_REPLAY_SCHEMA, RTC_LEGACY_REPLAY_SCHEMA):
        raise ValueError(f"{source}: RTC requires newly recorded actual-command feedback data")
    scale = execution_action_scale(info.get("execution_action_scale", info.get("policy_eef_delta_scale")))
    for key in ("policy_eef_delta_scale", "droid_eef_delta_scale"):
        if key in info and not np.allclose(execution_action_scale(info[key]), scale, rtol=1e-6, atol=0):
            raise ValueError(f"{source}: {key} disagrees with execution_action_scale")
    if "actions" in transition:
        action = np.asarray(transition["actions"])
        if action.shape != (7,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError(f"{source}: RTC replay actions must be finite normalized 7-D values in [-1,1]")


class DroidRTCServerEnv(DroidPolicyServerEnv):
    """Single-action RTC adapter; no multi-action prefix conditioning is claimed.

    H=1's generated slot is after the latency budget. Its immutable prefix is
    empty and its in-chunk delay is zero, so the existing single-step actor is
    a valid generator for that window. DROID retains all scheduling authority.
    """

    rtc_enabled = True

    def __init__(self, fake_env=False, save_video=False, config=None, *, classifier_data_collection=False):
        super().__init__(fake_env=True, save_video=save_video, config=config)
        self.fake_env = bool(fake_env)
        self.classifier_data_collection = bool(classifier_data_collection)
        self.eef_control_protocol = EEF_CONTROL_PROTOCOL
        self._cv = threading.Condition(threading.RLock())
        self._inference_lock = threading.Lock()
        self._feedback_lock = threading.Lock()
        self._sockets = set()
        self._policy_callback = None
        self.format_observation = lambda obs: obs
        self._policy_enabled = False
        self._generation = 0
        self._latest_wire = None
        self._latest_sample_time = float("-inf")
        self._replay_after = float("-inf")
        self._identity = None
        self._retired_episodes = set()
        self._pending_boundary = None
        self._feedback_error = None
        self._transitions = queue.Queue(maxsize=256)
        self._seen_events = OrderedDict()
        self._observations = OrderedDict()
        self._session_scales = OrderedDict()
        self._feedback_events = Counter()
        self._feedback_exclusions = Counter()
        self._feedback_queued = 0
        self._last_execution = None
        self._last_exclusion = None
        self._min_feedback_delay = float("inf")
        self._feedback_backlog = 0.
        self._backlog_warned_at = float("-inf")
        self._late_epoch_transitions = 0
        self._droid_recoveries = 0
        self._feedback_disconnects = 0
        # request_id -> the observation and sampled action the policy produced.
        self._decisions = OrderedDict()
        # A POLICY row waits for its successor command to learn the next decision observation.
        self._pending_policy = None
        self._decision_stats = Counter()
        self._decision_clip_max = 0.
        self._decision_latency = deque(maxlen=512)
        self._metadata_action_scale = self.droid_action_scale.copy()
        self.raw_camera_mapping = dict(getattr(config, "RTC_CAMERA_MAPPING", {}))
        if not self.fake_env:
            self._start_server()

    def _server_metadata(self):
        metadata = super()._server_metadata()
        metadata.update(
            rtc_protocol=RTC_PROTOCOL, rtc_conditioning="prefix_and_delay",
            rtc_delta_reference=RTC_REFERENCE, action_chunk_size=1,
            supported_chunk_sizes=[1], rtc_feedback_protocol=RTC_FEEDBACK_PROTOCOL,
            rtc_initialization_protocol=RTC_INITIALIZATION_PROTOCOL,
            rtc_feedback_event_types=list(RTC_FEEDBACK_EVENT_TYPES),
            rtc_image_keys=list(self.camera_mapping.values()),
            rtc_replay_sensor_check=RTC_REPLAY_SENSOR_CHECK,
            action_scale_source="client_session",
            policy_eef_delta_scale=self._metadata_action_scale.tolist(),
            policy_translation_delta_scale_m=float(self._metadata_action_scale[0]),
            policy_rotation_delta_scale_rad=float(self._metadata_action_scale[3]),
            policy_to_droid_scale=[1.] * 6,
            policy_gripper_action_space="signed_close_hold_open",
            action_layout=["dx", "dy", "dz", "drx", "dry", "drz", "gripper_command"],
            replay_observation_delay_steps=0, replay_schema=RTC_REPLAY_SCHEMA,
        )
        return metadata

    def set_policy(self, callback):
        """callback(formatted_obs) -> (7-D policy action, policy version)."""
        with self._cv:
            self._policy_callback = callback

    def pause_policy(self, *, discard_transitions=True):
        with self._cv:
            self._policy_enabled = False
            self._generation += 1
            self._pending_policy = None
            while discard_transitions and not self._transitions.empty():
                self._transitions.get_nowait()

    def _converter(self, wire):
        # _construct_obs and _wire_action mutate their receiver. A separate
        # view per call keeps inference/feedback/Gym state from racing.
        converter = copy.copy(self)
        with self._cv:
            converter._reset_pose = self._reset_pose
        converter._current_protocol_obs = wire
        converter.eef_control_protocol = EEF_CONTROL_PROTOCOL
        scale = execution_action_scale(wire["observation/eef_action_scale"])
        converter.action_scale = scale.copy()
        converter.droid_action_scale = scale.copy()
        converter.policy_to_droid_scale = np.ones(6)
        converter.policy_translation_delta_scale = converter.translation_delta_scale = float(scale[0])
        converter.policy_rotation_delta_scale = converter.rotation_delta_scale = float(scale[3])
        return converter

    def _model_obs(self, wire):
        return self._converter(wire)._construct_obs(wire)

    def _wire_observation(self, observation, *, reference=None, allow_gripper=True, scale=None):
        """Convert either policy-builder fields or raw RTC journal snapshots."""
        if "robot_state" in observation:
            state = observation["robot_state"]
            wrench = observation.get("force_torque", {})
            if isinstance(wrench, dict):
                wrench = wrench.get("wrench", wrench.get("raw_wrench", np.zeros(6)))
            wire = {
                "observation/cartesian_position": np.asarray(state["cartesian_position"], dtype=float),
                "observation/gripper_position": np.asarray([state["gripper_position"]]),
                "observation/force_torque": np.asarray(wrench),
            }
            if "tcp_vel" in state:
                wire["observation/tcp_vel"] = np.asarray(state["tcp_vel"])
            images = observation.get("image", {})
            for name, wire_key in self.camera_mapping.items():
                camera_key = self.raw_camera_mapping.get(name)
                if camera_key is None or camera_key not in images:
                    raise ValueError(f"RTC_CAMERA_MAPPING[{name!r}] must select a raw DROID image key")
                image = np.asarray(images[camera_key])
                if image.ndim != 3 or image.shape[-1] not in (3, 4):
                    raise ValueError(f"Invalid RTC camera image {camera_key!r}")
                if image.shape[-1] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
                # Match DROID build_policy_obs: aspect-preserving, centered pad.
                height, width = image.shape[:2]
                if (height, width) != (self.image_size, self.image_size):
                    ratio = max(width / self.image_size, height / self.image_size)
                    width, height = int(width / ratio), int(height / ratio)
                    resized = Image.fromarray(image).resize((width, height), resample=Image.Resampling.BILINEAR)
                    padded = Image.new(resized.mode, (self.image_size, self.image_size), 0)
                    padded.paste(resized, ((self.image_size - width) // 2, (self.image_size - height) // 2))
                    image = np.asarray(padded)
                if np.issubdtype(image.dtype, np.floating):
                    image = (image * 255).astype(np.uint8)
                wire[wire_key] = image
        else:
            wire = dict(observation)
        pose = self._require_vector(wire, ("observation/cartesian_position", "state.cartesian_position"), 6, dtype=float)
        reference = pose if reference is None else np.asarray(reference, dtype=float)
        if reference.shape != (6,) or not np.isfinite(reference).all():
            raise ValueError("RTC reference_pose must contain six finite values")
        if not np.allclose(reference, pose, atol=2e-6, rtol=1e-6):
            raise ValueError("RTC reference_pose must be the request observation sample")
        wire.update({
            "eef_control_protocol": EEF_CONTROL_PROTOCOL,
            "observation/eef_reference_cartesian_position": reference.copy(),
            "observation/gripper_action_enabled": np.array([allow_gripper], dtype=bool),
        })
        if scale is not None:
            scale = execution_action_scale(scale)
            declared = wire.get("observation/eef_action_scale", wire.get("eef_action_scale"))
            if declared is not None and not np.allclose(execution_action_scale(declared), scale, rtol=1e-6, atol=0):
                raise ValueError("RTC observation scale disagrees with its session/request")
            wire["observation/eef_action_scale"] = scale.copy()
        gripper = self._require_vector(wire, ("observation/gripper_position", "state.gripper_position"), 1)
        if not 0 <= gripper[0] <= 1:
            raise ValueError("RTC gripper observation must be in [0, 1]")
        return wire

    def _session_scale(self, episode_id, declared=None):
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("RTC scale requires episode_id")
        scale = None if declared is None else execution_action_scale(declared)
        with self._cv:
            known = self._session_scales.get(episode_id)
            if scale is None:
                if known is None:
                    raise ValueError("Missing execution_action_scale; initialize the RTC session first")
                return known.copy()
            if known is not None and not np.allclose(known, scale, rtol=1e-6, atol=0):
                raise ValueError("execution_action_scale changed within an RTC episode; initialize a new episode")
            self._session_scales[episode_id] = scale
            self._session_scales.move_to_end(episode_id)
            while len(self._session_scales) > 128:
                self._session_scales.popitem(last=False)
            return scale.copy()

    def _initialize(self, message):
        if message.get("rtc_protocol") != RTC_PROTOCOL:
            raise ValueError("RTC initialization requires the observation-reference protocol")
        if type(message.get("chunk_size")) is not int or message["chunk_size"] != 1:
            raise ValueError("HIL-SERL RTC supports chunk_size=1 only")
        if not np.isclose(message.get("action_dt", np.nan), 1 / self.hz, rtol=1e-6, atol=0):
            raise ValueError("RTC initialization action_dt does not match CONTROL_HZ")
        if message.get("policy_gripper_action_space") != "signed_close_hold_open":
            raise ValueError("RTC requires signed_close_hold_open gripper commands")
        if "execution_action_scale" not in message:
            raise ValueError("RTC initialization requires execution_action_scale")
        scale = self._session_scale(message.get("episode_id"), message["execution_action_scale"])
        with self._cv:
            self.action_scale = scale.copy()
            self.droid_action_scale = scale.copy()
        return {"status": "initialized", "rtc_initialization_protocol": RTC_INITIALIZATION_PROTOCOL,
                "rtc_protocol": RTC_PROTOCOL, "episode_id": message["episode_id"],
                "execution_action_scale": scale.tolist(), "action_dt": message["action_dt"],
                "chunk_size": 1, "policy_gripper_action_space": "signed_close_hold_open"}

    def _normalized_wire_action(self, converter, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("RTC policy action must contain seven finite normalized values")
        action = np.clip(action, -1, 1)
        rotation = Rotation.from_euler("xyz", converter.curr_cartesian_position[3:])
        # Isotropic xyz and rotvec groups make the physical scale cancel in
        # this coordinate change. Only DROID decodes the transmitted delta.
        wire = np.r_[rotation.apply(action[:3]), rotation.apply(action[3:6]), action[6]]
        wire = np.clip(wire, -1, 1)
        if converter.workspace is not None:
            pose = converter.curr_cartesian_position[:3]
            scale = converter.droid_action_scale[:3]
            target = np.clip(pose + wire[:3] * scale, *converter.workspace)
            wire[:3] = np.clip((target - pose) / scale, -1, 1)
        from serl_launcher.utils.gripper_utils import discretize_gripper_command
        wire[-1] = discretize_gripper_command(action[-1], deadband=0.)
        if not converter._command_flag(converter._current_protocol_obs, "gripper_action_enabled"):
            wire[-1] = 0.
        return wire.astype(np.float32)

    def _infer(self, request):
        started_ns = time.monotonic_ns()
        if request.get("rtc_protocol") != RTC_PROTOCOL or request.get("delta_reference") != RTC_REFERENCE:
            raise ValueError("RTC requires the chunk-observation reference protocol")
        if type(request.get("chunk_size")) is not int or request["chunk_size"] != 1:
            raise ValueError("HIL-SERL RTC supports chunk_size=1 only")
        for key in ("control_epoch", "obs_step", "plan_start_step", "expected_delay_steps"):
            if type(request.get(key)) is not int or request[key] < 0:
                raise ValueError(f"RTC {key} must be a nonnegative integer")
        if request["expected_delay_steps"] != 0 or request["plan_start_step"] <= request["obs_step"]:
            raise ValueError("RTC H=1 requires a future slot and zero in-chunk delay")
        if not np.isclose(request["action_dt"], 1 / self.hz, rtol=1e-6, atol=0):
            raise ValueError("RTC action_dt does not match CONTROL_HZ")
        for key in ("episode_id", "request_id", "obs_id"):
            if not isinstance(request.get(key), str) or not request[key]:
                raise ValueError(f"RTC requires {key}")
        if not isinstance(request.get("allow_gripper"), bool):
            raise ValueError("RTC allow_gripper must be boolean")
        if request.get("policy_gripper_action_space", "signed_close_hold_open") != "signed_close_hold_open":
            raise ValueError("RTC requires signed_close_hold_open gripper commands")
        scale = self._session_scale(request["episode_id"], request["execution_action_scale"])
        wire = self._wire_observation(request["observation"], reference=request["reference_pose"],
                                      allow_gripper=request["allow_gripper"], scale=scale)
        reference_gripper = float(request["reference_gripper"])
        measured = self._require_vector(wire, ("observation/gripper_position", "state.gripper_position"), 1)[0]
        if not np.isfinite(reference_gripper) or not np.isclose(reference_gripper, measured, atol=1e-6):
            raise ValueError("RTC reference_gripper must match the request observation")
        self._publish_observation(wire, request.get("obs_collected_time"))
        validated_ns = time.monotonic_ns()
        with self._inference_lock:
            acquired_ns = time.monotonic_ns()
            with self._cv:
                callback, enabled, generation = self._policy_callback, (
                    self._policy_enabled and self._feedback_error is None and not self._stop.is_set()
                ), self._generation
            converter = self._converter(wire)
            obs = converter._construct_obs(wire)
            model_obs = self.format_observation(obs)
            callback_start_ns = time.monotonic_ns()
            decided = callback is not None and enabled
            result = callback(model_obs) if decided else (np.zeros(7, dtype=np.float32), "hold")
            action, version = result[:2]
            diagnostics = result[2] if len(result) == 3 else None
            # Materialize asynchronous device results before stopping the timer.
            action = np.asarray(action)
            callback_end_ns = time.monotonic_ns()
            with self._cv:
                if (not self._policy_enabled or generation != self._generation
                        or self._feedback_error is not None or self._stop.is_set()):
                    decided = False
                    action, version = np.zeros(7, dtype=np.float32), "hold"
            wire_action = self._normalized_wire_action(converter, action)
            if decided:
                self._record_decision(request, wire, converter, action, wire_action, diagnostics)
            ended_ns = time.monotonic_ns()
            response = {key: request[key] for key in ("episode_id", "control_epoch", "request_id", "action_dt")}
            response.update(rtc_protocol=RTC_PROTOCOL, delta_reference=RTC_REFERENCE,
                            chunk_id=f"{request['request_id']}:chunk", start_step=request["plan_start_step"],
                            actions=wire_action[None], policy_version=str(version),
                            server_timing={
                                "validation_ms": (validated_ns - started_ns) / 1e6,
                                "inference_lock_wait_ms": (acquired_ns - validated_ns) / 1e6,
                                "observation_conversion_ms": (callback_start_ns - acquired_ns) / 1e6,
                                "policy_callback_ms": (callback_end_ns - callback_start_ns) / 1e6,
                                "action_conversion_ms": (ended_ns - callback_end_ns) / 1e6,
                                "infer_handler_ms": (ended_ns - started_ns) / 1e6,
                            })
            return response

    def _record_decision(self, request, wire, converter, action, wire_action, diagnostics=None):
        """Keep what the policy saw and sampled until its executed command reports back."""
        # The replay label is the action in the policy's action box. Base-frame
        # rotation and workspace clipping stay part of the environment, as in
        # synchronous HIL-SERL where the env clips inside step().
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        rotation = Rotation.from_euler("xyz", converter.curr_cartesian_position[3:])
        unclipped = np.r_[rotation.apply(action[:3]), rotation.apply(action[3:6])]
        clip = float(np.max(np.abs(unclipped - wire_action[:6])))
        with self._cv:
            self._decisions[request["request_id"]] = {
                "wire": wire, "action": action.copy(),
                "identity": (request["episode_id"], request["control_epoch"]),
                "obs_collected_time": request.get("obs_collected_time"),
                "wire_clip": clip,
                "diagnostics": copy.deepcopy(diagnostics),
            }
            self._decisions.move_to_end(request["request_id"])
            while len(self._decisions) > RTC_DECISION_CACHE_SIZE:
                self._decisions.popitem(last=False)
            self._decision_stats["requests"] += 1
            self._decision_stats["wire_clipped"] += int(clip > 1e-5)
            self._decision_clip_max = max(self._decision_clip_max, clip)
            if "observation/tcp_vel" not in wire and "state.tcp_vel" not in wire:
                self._decision_stats["tcp_vel_missing"] += 1

    def _decision_diagnostics(self):
        with self._cv:
            stats = dict(self._decision_stats)
            latency = np.asarray(self._decision_latency, dtype=float)
            clip_max = self._decision_clip_max
        requests = max(stats.get("requests", 0), 1)
        result = {**stats, "wire_clipped_ratio": round(stats.get("wire_clipped", 0) / requests, 3),
                  "wire_clip_max": round(clip_max, 4)}
        if latency.size:
            result.update(decision_to_send_s_p50=round(float(np.percentile(latency, 50)), 4),
                          decision_to_send_s_p95=round(float(np.percentile(latency, 95)), 4),
                          decision_to_send_s_max=round(float(latency.max()), 4))
        return result

    def _queue_sample(self, sample, next_observation):
        """Caller holds _cv. sample = (obs_wire, next_wire, reward, done, truncated, info)."""
        obs_wire, next_wire, reward, done, truncated, info = sample
        info["replay_next_observation"] = next_observation
        self._decision_stats[f"next_{next_observation}"] += 1
        try:
            self._transitions.put_nowait((obs_wire, next_wire, reward, done, truncated, info))
        except queue.Full as error:
            raise RuntimeError("RTC actor feedback queue full; retain PC2 journal for retry") from error
        self._feedback_queued += 1
        self._cv.notify_all()

    def _resolve_pending_policy(self, event):
        """Caller holds _cv. Complete the waiting POLICY row with its successor's decision frame."""
        pending, self._pending_policy = self._pending_policy, None
        if pending is None:
            return
        sample, next_command_id = pending
        if event.get("command_id") != next_command_id:
            # The successor's event was lost. sample[1] is its pre-observation,
            # the next best state.
            self._queue_sample(sample, "command_unseen")
            return
        decision = self._decisions.get(event.get("request_id")) if event.get("source") == "POLICY" else None
        if decision is not None and decision["identity"] == (event.get("episode_id"), event.get("control_epoch")):
            self._queue_sample((sample[0], decision["wire"], *sample[2:]), "decision")
        else:
            # HUMAN/HOLD successors are chosen at their pre-observation (sample[1]).
            self._queue_sample(sample, "pre_observation")

    def _publish_observation(self, wire, sampled_at=None):
        with self._cv:
            if sampled_at is not None:
                sampled_at = float(sampled_at)
                if not np.isfinite(sampled_at):
                    raise ValueError("RTC observation sample time must be finite")
                if sampled_at < self._latest_sample_time:
                    return
                self._latest_sample_time = sampled_at
            self._latest_wire = wire
            scale = execution_action_scale(wire["observation/eef_action_scale"])
            # Expose the latest accepted scale for legacy diagnostics only.
            # Converters/replay always use their own message's frozen scale.
            self.action_scale = scale.copy()
            self.droid_action_scale = scale.copy()
            if self._reset_pose is None:
                self._reset_pose = self._eef_reference_pose(wire).copy()
            self._cv.notify_all()

    def _resolve_observation(self, observation, obs_id, scale):
        if observation is None:
            return None
        if not obs_id:
            raise ValueError("RTC observation requires obs_id")
        if "__obs_ref__" in observation:
            key = observation["__obs_ref__"]
            if key != obs_id:
                raise ValueError(f"RTC observation reference does not match obs_id: {key!r}")
            if key not in self._observations:
                raise RTCObservationRequired(key)
            wire = self._observations[key]
        else:
            wire = self._wire_observation(observation, scale=scale)
            # Validate images/state once at ingress, before acknowledging.
            self._model_obs(wire)
            self._observations[obs_id] = wire
        self._observations.move_to_end(obs_id)
        while len(self._observations) > 512:
            self._observations.popitem(last=False)
        return wire

    def _feedback(self, event):
        if not isinstance(event, dict) or not isinstance(event.get("event_id"), str) or not event["event_id"]:
            raise ValueError("RTC feedback requires an idempotent event_id")
        with self._feedback_lock:
            if event["event_id"] in self._seen_events:
                return
            with self._cv:
                self._feedback_events[str(event.get("type", "unknown"))] += 1
                if event.get("type") in ("execution", "transition", "transition_incomplete"):
                    self._last_execution = {key: event.get(key) for key in (
                        "source", "submission_status", "pre_observation_valid", "reason")}
                if event.get("type") == "transition":
                    self._track_feedback_backlog(event.get("send_time"))
            needs_pixels = event.get("type") in ("observation", "execution", "transition", "transition_incomplete")
            identity = (event.get("episode_id"), event.get("control_epoch"))
            if needs_pixels and (not isinstance(identity[0], str) or type(identity[1]) is not int or identity[1] < 0):
                raise ValueError("RTC observations/transitions require episode_id and nonnegative control_epoch")
            if identity[0] is not None and identity[1] is not None:
                with self._cv:
                    previous = self._identity
                    older_epoch = previous is not None and identity[0] == previous[0] and identity[1] < previous[1]
                    # PC2 emits a command's transition when the next command is
                    # submitted, so a takeover/return mode event can precede the
                    # last transition of its epoch. It is still a complete command
                    # of this DROID episode; the actor's pause/send-time cutoff
                    # below decides membership. Other late events stay excluded.
                    late_transition = older_epoch and event.get("type") == "transition"
                    stale = identity[0] in self._retired_episodes or (older_epoch and not late_transition)
                    if late_transition and not stale:
                        self._late_epoch_transitions += 1
                    elif not stale:
                        if previous is not None and identity[0] != previous[0]:
                            self._retired_episodes.add(previous[0])
                            self._latest_sample_time = float("-inf")
                            self._replay_after = float("-inf")
                            self._pending_boundary = "droid_session_ended"
                            # Mode switches keep queued commands; only a new
                            # DROID session invalidates them.
                            self._pending_policy = None
                            while not self._transitions.empty():
                                self._transitions.get_nowait()
                        if event.get("type") == "recovery_boundary":
                            # DROID cleared a robot fault and continues this
                            # session. The aborted command yields no transition
                            # (transition_boundary), so no sample spans the
                            # fault; keep the episode and its data going.
                            self._droid_recoveries += 1
                            print(f"[DROID RTC] DROID recovered a robot fault (#{self._droid_recoveries}); "
                                  "the episode continues.", flush=True)
                        self._identity = identity
                if stale:
                    with self._cv:
                        self._feedback_exclusions["retired_episode_or_epoch"] += 1
                    return
            scale = self._session_scale(identity[0], event.get("execution_action_scale")) if needs_pixels else None
            before = self._resolve_observation(event.get("observation"), event.get("obs_id"), scale) if needs_pixels else None
            after = self._resolve_observation(event.get("next_observation"), event.get("next_obs_id"), scale) if needs_pixels else None
            if before is not None:
                sampled_at = event.get("obs_collected_time", event.get("collected_time"))
                if after is not None and sampled_at is not None:
                    sampled_at += float(event["dt"])
                self._publish_observation(after if after is not None else before, sampled_at)
            # Image labels do not need an action suitable for SAC replay.
            # Resolve/validate camera observations above, but leave all action
            # replay validation and queues to training/demo environments.
            if not self.classifier_data_collection and event.get("type") in ("transition", "transition_incomplete"):
                # This command is the successor of any waiting POLICY row.
                with self._cv:
                    self._resolve_pending_policy(event)
            if not self.classifier_data_collection and event.get("type") == "transition":
                sample = self._executed_transition(event, before, after)
                with self._cv:
                    if (sample is not None and self._policy_enabled
                            and float(event.get("send_time", float("-inf"))) >= self._replay_after):
                        if (event["source"] == "POLICY" and not sample[3] and not sample[4]
                                and event.get("next_command_id")):
                            self._pending_policy = (sample, event["next_command_id"])
                        else:
                            self._queue_sample(sample, "terminal" if sample[3] or sample[4] else "pre_observation")
                    elif sample is None:
                        self._feedback_exclusions[self._last_exclusion or "invalid_transition"] += 1
                    elif not self._policy_enabled:
                        self._feedback_exclusions["episode_paused_or_resetting"] += 1
                    else:
                        self._feedback_exclusions["sent_before_episode_start"] += 1
            self._seen_events[event["event_id"]] = None
            while len(self._seen_events) > 32768:
                self._seen_events.popitem(last=False)

    def _track_feedback_backlog(self, send_time):
        """Arrival delay beyond the best seen; clock offsets cancel. Caller holds _cv."""
        if not isinstance(send_time, (int, float)) or not np.isfinite(send_time):
            return
        now = time.monotonic()
        delay = now - float(send_time)
        self._min_feedback_delay = min(self._min_feedback_delay, delay)
        self._feedback_backlog = delay - self._min_feedback_delay
        if self._feedback_backlog > RTC_FEEDBACK_BACKLOG_WARNING_S and now - self._backlog_warned_at > 10:
            self._backlog_warned_at = now
            print(f"[DROID RTC] Feedback arrives {self._feedback_backlog:.1f} s behind real time; "
                  "transitions sent before Space/reset will be excluded. Check that PC2 uploads only "
                  f"{list(RTC_FEEDBACK_EVENT_TYPES)} and its network link.", flush=True)

    def _feedback_diagnostics(self):
        with self._cv:
            return {"events": dict(self._feedback_events), "exclusions": dict(self._feedback_exclusions),
                    "queued_samples": self._feedback_queued, "feedback_backlog_s": round(self._feedback_backlog, 3),
                    "late_epoch_transitions": self._late_epoch_transitions,
                    "droid_recoveries": self._droid_recoveries, "feedback_disconnects": self._feedback_disconnects,
                    "last_execution": copy.deepcopy(self._last_execution),
                    "decisions": self._decision_diagnostics()}

    def _executed_transition(self, event, before, after):
        # Local classifier/keyboard supplies task reward; PC2's training_ready
        # may be false solely because no task outcome hook is installed there.
        self._last_exclusion = None
        sensor_check = event.get("post_sensor_check")
        for excluded, reason in (
            (before is None or after is None, "missing_pre_or_post_observation"),
            (event.get("source") not in ("POLICY", "HUMAN"), "hold_or_non_motion_source"),
            (event.get("submission_status") != "rpc_returned", "submission_not_acknowledged"),
            (event.get("pre_observation_valid") is not True, "invalid_pre_observation"),
            (event.get("action_label_kind") != "commanded_not_measured", "missing_command_label"),
            (not isinstance(sensor_check, dict)
             or sensor_check.get("protocol") not in RTC_ACCEPTED_SENSOR_CHECKS
             or sensor_check.get("valid") is not True,
             "post_sensor_timestamps_unverified_or_stale"),
        ):
            if excluded:
                self._last_exclusion = reason
                return None
        if set(event.get("missing_outcome_fields", [])) - {"reward", "terminated", "truncated"}:
            self._last_exclusion = "missing_execution_fields"
            return None
        if (not event.get("command_id") or type(event.get("control_step")) is not int
                or event["control_step"] < 0 or not np.isfinite(event.get("dt", np.nan)) or event["dt"] <= 0
                or not np.isfinite(event.get("send_time", np.nan)) or not np.isfinite(event.get("reward", 0))):
            raise ValueError("RTC transition requires command identity, finite times and task reward")
        pose = self._eef_reference_pose(before)
        scale = execution_action_scale(before["observation/eef_action_scale"])
        target = np.asarray(event.get("sent_target"), dtype=float)
        if target.shape != (7,) or not np.isfinite(target).all() or not 0 <= target[-1] <= 1:
            raise ValueError("RTC sent_target must contain a finite pose and gripper target")
        rotation = Rotation.from_euler("xyz", pose[3:])
        delta = np.r_[target[:3] - pose[:3],
                      (Rotation.from_euler("xyz", target[3:6]) * rotation.inv()).as_rotvec()]
        # Re-encode the actual submitted target at its actual pre-observation.
        # HUMAN rows use it as their label; POLICY rows keep it as a diagnostic
        # and are labelled with the sampled action at the inference observation.
        normalized = np.r_[rotation.inv().apply(delta[:3]), rotation.inv().apply(delta[3:])] / scale
        outside_box = bool(np.any(np.abs(normalized) > 1 + 2e-5))
        if outside_box and event["source"] == "HUMAN":
            self._last_exclusion = "executed_target_outside_normalized_action_box"
            return None  # A delayed target outside the SAC action box cannot be silently clipped.
        label = np.asarray(event.get("learning_action"), dtype=float)
        if label.shape != (7,) or not np.isfinite(label).all() or label[-1] not in (-1., 0., 1.):
            raise ValueError("RTC learning_action requires six base deltas and a signed gripper command")
        label = np.clip(label, -1, 1)
        source_pose = np.asarray(event.get("action_reference_pose", pose), dtype=float)
        if source_pose.shape != (6,) or not np.isfinite(source_pose).all():
            raise ValueError("RTC action_reference_pose must contain six finite values")
        source_delta = np.r_[target[:3] - source_pose[:3],
            (Rotation.from_euler("xyz", target[3:6]) * Rotation.from_euler("xyz", source_pose[3:]).inv()).as_rotvec()]
        # DROID's absolute pose bounds clip the target in Euler angles. That can
        # stretch another rotation-vector component slightly past the action box,
        # and DROID then sends the box-clipped label. Accept that small overflow;
        # a larger one means the target is not the labelled command.
        source_label = source_delta / scale
        label_box_clipped = bool(np.any(np.abs(source_label) > 1 + 2e-5))
        label_matches = np.allclose(label[:6] * scale, np.clip(source_label, -1, 1) * scale, atol=2e-6, rtol=1e-5)
        overflow = np.max(np.abs(source_label))
        if label_matches and RTC_LABEL_BOX_OVERFLOW_TOLERANCE < overflow <= RTC_LABEL_BOUND_PULLBACK_LIMIT:
            # 1.114 on 2026-10-20: pitch -0.119 vs console bound -0.087. DROID
            # labelled it consistently, but the target is not the command, so
            # drop the row instead of stopping the run.
            self._last_exclusion = "target_bound_clip_exceeds_action_box"
            return None
        if not label_matches or overflow > RTC_LABEL_BOUND_PULLBACK_LIMIT:
            raise ValueError(
                "RTC learning_action does not describe sent_target at action_reference_pose "
                f"(command_id={event.get('command_id')}, source={event.get('source')}, "
                f"max_normalized_target={overflow:.6g}, "
                f"max_label_error={np.max(np.abs(label[:6] - np.clip(source_label, -1, 1))):.6g})"
            )
        if label_box_clipped:
            with self._cv:
                self._decision_stats["label_box_clipped"] += 1
        gripper = label[-1]
        if gripper != 0 and not np.isclose(target[-1], float(gripper == -1), atol=1e-6):
            raise ValueError("RTC signed gripper label disagrees with sent_target")
        action = np.r_[np.clip(normalized, -1, 1), gripper].astype(np.float32)
        info = {key: event.get(key) for key in (
            "episode_id", "control_epoch", "command_id", "control_step", "request_id", "chunk_id",
            "chunk_index", "policy_version", "obs_id", "next_obs_id", "dt", "command_duration_until_next_submit_s",
            "submission_status", "adoption_status", "source",
            "post_sensor_check",
        )}
        info.update(replay_schema=RTC_REPLAY_SCHEMA, replay_observation_delay_steps=0,
                    action_reference_pose=source_pose.copy(), learning_action=label.astype(np.float32),
                    execution_action_scale=scale.tolist(),
                    policy_eef_delta_scale=scale.tolist(), droid_eef_delta_scale=scale.tolist(),
                    transition_valid=True, eef_control_protocol=EEF_CONTROL_PROTOCOL,
                    hil_action_valid=event["source"] == "HUMAN", executed_policy_action=action,
                    session_id=event["episode_id"], succeed=False)
        if event.get("terminated"):
            info["succeed"] = bool(event.get("reward", 0))
        if event["source"] == "HUMAN":
            info["intervene_action"] = action.copy()
        if event.get("hil_action") is not None:
            hil_action = np.asarray(event["hil_action"], dtype=float)
            if hil_action.shape not in ((6,), (7,)) or not np.isfinite(hil_action).all():
                raise ValueError("RTC hil_action must contain six/seven finite normalized values")
            info["hil_action"] = np.clip(hil_action, -1, 1).astype(np.float32)
        observation, replay_action = before, action.copy()
        if event["source"] == "POLICY":
            with self._cv:
                decision = self._decisions.get(event.get("request_id"))
                if decision is None or decision["identity"] != (event["episode_id"], event["control_epoch"]):
                    self._last_exclusion = "missing_decision_observation"
                    return None
                observation, replay_action = decision["wire"], decision["action"].copy()
                collected = decision["obs_collected_time"]
                if isinstance(collected, (int, float)) and np.isfinite(collected):
                    info["decision_to_send_s"] = float(event["send_time"]) - float(collected)
                    self._decision_latency.append(info["decision_to_send_s"])
            info.update(executed_action_outside_box=outside_box, decision_wire_clip=decision["wire_clip"])
            if decision.get("diagnostics") is not None:
                info["policy_diagnostics"] = copy.deepcopy(decision["diagnostics"])
        info["replay_action"] = replay_action
        return (observation, after, float(event.get("reward", 0)), bool(event.get("terminated", False)),
                bool(event.get("truncated", False)), info)

    def _handle_connection(self, ws):
        # Feedback and inference have independent sockets. Opening feedback
        # must never close or wait for the inference connection.
        role = None
        with self._cv:
            self._sockets.add(ws)
        try:
            ws.send(pack_message(self._server_metadata()))
            for payload in ws:
                if not isinstance(payload, bytes):
                    raise ValueError("RTC messages must use binary MessagePack")
                message = unpack_message(payload)
                kind = message.get("message_type")
                if kind not in ("rtc_initialize", "rtc_infer", "rtc_feedback"):
                    raise ValueError("RTC accepts rtc_initialize/rtc_infer/rtc_feedback only")
                connection_role = "rtc_infer" if kind == "rtc_initialize" else kind
                if role is not None and role != connection_role:
                    raise ValueError("Use independent RTC inference and feedback connections")
                role = connection_role
                if kind == "rtc_initialize":
                    response = self._initialize(message)
                elif kind == "rtc_infer":
                    response = self._infer(message)
                else:
                    event = message.get("event")
                    try:
                        self._feedback(event)
                    except RTCObservationRequired as error:
                        # Do not latch a fatal ingress error or ACK this event.
                        # The sender must retry the same ID with its exact pixels.
                        ws.send(pack_message({"status": "observation_required", "event_id": event["event_id"],
                                              "missing_observation_ids": [error.obs_id]}))
                        continue
                    response = {"status": "accepted", "event_id": event["event_id"], "meaning": "ingress_received",
                        "observation_ids": [event[key] for key in ("obs_id", "next_obs_id")
                                            if event.get(key) in self._observations]}
                ws.send(pack_message(response))
        except ConnectionClosed as error:
            # PC2 drops a failed feedback socket and reconnects within the same
            # session, or closes it when a rollout stops. Neither is a malformed
            # event; the episode continues until Space/Shift, the horizon, or a
            # new DROID session ends it.
            if not self._stop.is_set():
                print(f"[DROID RTC] {role or 'client'} connection closed: {error}; the episode continues "
                      "and waits for a new connection (a new DROID rollout ends it).", flush=True)
        except Exception as error:
            if not self._stop.is_set():
                # Inference runs independently of Gym. Disable it before any
                # socket I/O or the actor's main thread can report this error.
                with self._cv:
                    self.pause_policy()
                    if role == "rtc_feedback":
                        self._feedback_error = error
                    self._cv.notify_all()
                try:
                    ws.send(f"RTC service error: {type(error).__name__}: {error}")
                except Exception:
                    pass
                if role == "rtc_feedback":
                    print(f"[DROID RTC] Feedback ingress error: {type(error).__name__}: {error}", flush=True)
        finally:
            with self._cv:
                self._sockets.discard(ws)
                if role == "rtc_feedback" and not self._stop.is_set():
                    self._feedback_disconnects += 1

    def reset(self, **kwargs):
        self.pause_policy()
        decisions = self._decision_diagnostics()
        if decisions.get("requests"):
            print(f"[DROID RTC] Policy decisions so far: {decisions}", flush=True)
        with self._cv:
            while (self._latest_wire is None and not self._stop.is_set()
                   and self._feedback_error is None):
                self._cv.wait(.1)
            if self._feedback_error is not None:
                raise RuntimeError("RTC feedback ingress failed; restart after repairing the rejected event") from self._feedback_error
            if self._stop.is_set():
                raise RuntimeError("RTC policy server has been closed")
            wire = self._latest_wire
            self._reset_pose = self._eef_reference_pose(wire).copy()
            self._replay_after = self._latest_sample_time
            self._pending_boundary = None
            while not self._transitions.empty():
                self._transitions.get_nowait()
            self.curr_path_length = 0
            self._current_obs = self._model_obs(wire)
            self.curr_cartesian_position = self._eef_reference_pose(wire).copy()
            self.curr_gripper_position = float(self._current_obs["state"]["gripper_pose"][0])
            self.last_state = wire
            self._policy_enabled = True
        return copy.deepcopy(self._current_obs), {"succeed": False, "rtc_protocol": RTC_PROTOCOL}

    def step(self, action):
        # action is deliberately not an inference response. The inference
        # thread samples its own request observation through set_policy().
        deadline = time.monotonic() + 1 / self.hz
        with self._cv:
            while (self._transitions.empty() and self._pending_boundary is None
                   and not self._stop.is_set() and self._feedback_error is None):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cv.wait(remaining)
            if self._feedback_error is not None:
                error = self._feedback_error
                self.pause_policy()
                raise RuntimeError(
                    f"RTC feedback ingress failed: {type(error).__name__}: {error}; retry from PC2 journal"
                ) from error
            if self._stop.is_set():
                raise RuntimeError("RTC policy server has been closed")
            if self._pending_boundary is not None:
                reason, self._pending_boundary = self._pending_boundary, None
                self.pause_policy()
                return copy.deepcopy(self._current_obs), 0, True, False, {"transition_valid": False,
                    "succeed": False, "termination_reason": reason, "eef_control_protocol": EEF_CONTROL_PROTOCOL}
            if self._transitions.empty():
                wire = self._latest_wire
                if wire is None:
                    raise RuntimeError("reset() must receive an RTC observation before step()")
                self._current_obs = self._model_obs(wire)
                self.curr_cartesian_position = self._eef_reference_pose(wire).copy()
                self.curr_gripper_position = float(self._current_obs["state"]["gripper_pose"][0])
                self.last_state = wire
                return copy.deepcopy(self._current_obs), 0, False, False, {"transition_valid": False, "succeed": False,
                    "transition_invalid_reason": "awaiting_executed_command", "eef_control_protocol": EEF_CONTROL_PROTOCOL,
                    **({"classifier_observation_valid": True} if self.classifier_data_collection else {}),
                    "rtc_feedback": self._feedback_diagnostics()}
            # observation: what the action was chosen from (POLICY: its inference
            # request; HUMAN: the pre-observation). after: the next such observation.
            before, after, reward, done, truncated, info = self._transitions.get_nowait()
        info["replay_observations"] = self.format_observation(self._model_obs(before))
        self._current_obs = self._model_obs(after)
        self.curr_cartesian_position = self._eef_reference_pose(after).copy()
        self.curr_gripper_position = float(self._current_obs["state"]["gripper_pose"][0])
        self.last_state = after
        self.curr_path_length += 1
        return copy.deepcopy(self._current_obs), reward, done, truncated, info

    def close(self):
        self.pause_policy()
        self._stop.set()
        with self._cv:
            sockets = list(self._sockets)
            self._cv.notify_all()
        for ws in sockets:
            ws.close()
        if self._server is not None:
            self._server.shutdown()
        if self._server_thread is not None:
            self._server_thread.join(timeout=2)
