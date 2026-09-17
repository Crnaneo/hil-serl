"""DROID-driven Gym environment for HIL-SERL.

The robot-side DROID process owns sensing, timing, intervention, and command
execution.  This environment only exposes a policy WebSocket server:

    DROID sends obs -> HIL-SERL infers -> server replies with one action
    -> DROID executes/sleeps -> DROID sends the next obs

That request/response sequence maps naturally onto Gym. ``reset()`` waits for
the first observation, while ``step(action)`` replies to the current request
and then waits for the next observation.
"""

from __future__ import annotations

import copy
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from urllib.parse import urlparse

import cv2
import gymnasium as gym
import msgpack
import numpy as np
import websockets.sync.server
from scipy.spatial.transform import Rotation

from serl_launcher.utils.gripper_utils import discretize_gripper_command


def _pack_array(value):
    """Encode NumPy values exactly like openpi_client.msgpack_numpy."""
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported NumPy dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    raise TypeError(f"Cannot MessagePack-encode {type(value).__name__}")


def _unpack_array(value):
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def pack_message(value) -> bytes:
    return msgpack.packb(value, default=_pack_array, use_bin_type=True)


def unpack_message(payload: bytes):
    return msgpack.unpackb(payload, object_hook=_unpack_array, raw=False)


@dataclass
class _PolicyRequest:
    connection_id: int
    session_id: str
    observation: dict
    response: queue.Queue
    received_at: float


@dataclass
class _ConnectionClosed:
    connection_id: int


class _StopServer:
    pass


class DroidPolicyServerEnv(gym.Env):
    """A Gym environment backed by DROID's client-driven policy protocol."""

    metadata = {"render_modes": []}

    def __init__(self, fake_env=False, save_video=False, config=None):
        super().__init__()
        self.config = config
        self.fake_env = bool(fake_env)
        self.save_video = bool(save_video)
        self.server_url = config.POLICY_SERVER_URL
        self.image_size = int(getattr(config, "IMAGE_SIZE", 128))
        self.camera_mapping = dict(config.CAMERA_MAPPING)
        self.max_episode_length = int(getattr(config, "MAX_EPISODE_LENGTH", 0))
        self.hz = float(getattr(config, "CONTROL_HZ", 10.0))

        # HIL-SERL actions are normalized EEF-frame deltas. Keep that policy
        # contract independent from DROID's larger base-frame IK limits.
        self.policy_translation_delta_scale = float(
            getattr(config, "HIL_SERL_TRANSLATION_DELTA_SCALE", 0.01)
        )
        self.policy_rotation_delta_scale = float(
            getattr(config, "HIL_SERL_ROTATION_DELTA_SCALE", 0.06)
        )
        self.action_scale = np.array(
            [self.policy_translation_delta_scale] * 3
            + [self.policy_rotation_delta_scale] * 3,
            dtype=np.float64,
        )

        # DROID RobotIKSolver.cartesian_velocity_to_delta constraints.
        self.translation_delta_scale = float(
            getattr(config, "DROID_TRANSLATION_DELTA_SCALE", 0.075)
        )
        self.rotation_delta_scale = float(
            getattr(config, "DROID_ROTATION_DELTA_SCALE", 0.15)
        )
        self.droid_action_scale = np.array(
            [self.translation_delta_scale] * 3 + [self.rotation_delta_scale] * 3,
            dtype=np.float64,
        )
        if np.any(self.action_scale <= 0) or np.any(self.droid_action_scale <= 0):
            raise ValueError("HIL-SERL and DROID Cartesian action scales must be positive")
        self.policy_to_droid_scale = self.action_scale / self.droid_action_scale
        worst_group_norms = np.array(
            [
                np.linalg.norm(self.policy_to_droid_scale[:3]),
                np.linalg.norm(self.policy_to_droid_scale[3:]),
            ]
        )
        if np.any(worst_group_norms > 1.0):
            print(
                "[DROID] Warning: configured HIL-SERL action scale can saturate "
                "DROID's translation/rotation group-norm clip; worst normalized "
                f"group norms={worst_group_norms.tolist()}"
            )
        self.gripper_motion_deadband = float(
            getattr(config, "GRIPPER_MOTION_DEADBAND", 0.01)
        )
        self.relative_pose = bool(getattr(config, "RELATIVE_POSE", True))

        self.action_space = gym.spaces.Box(
            low=np.full(7, -1.0, dtype=np.float32),
            high=np.full(7, 1.0, dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(
                            -np.inf, np.inf, shape=(6,), dtype=np.float32
                        ),
                        "tcp_vel": gym.spaces.Box(
                            -np.inf, np.inf, shape=(6,), dtype=np.float32
                        ),
                        "tcp_force": gym.spaces.Box(
                            -np.inf, np.inf, shape=(3,), dtype=np.float32
                        ),
                        "tcp_torque": gym.spaces.Box(
                            -np.inf, np.inf, shape=(3,), dtype=np.float32
                        ),
                        "gripper_pose": gym.spaces.Box(
                            0.0, 1.0, shape=(1,), dtype=np.float32
                        ),
                    }
                ),
                "images": gym.spaces.Dict(
                    {
                        name: gym.spaces.Box(
                            0,
                            255,
                            shape=(self.image_size, self.image_size, 3),
                            dtype=np.uint8,
                        )
                        for name in self.camera_mapping
                    }
                ),
            }
        )

        self.curr_path_length = 0
        self.curr_cartesian_position = None
        self.curr_gripper_position = 0.0
        self.last_state = None
        self._reset_pose = None
        self._current_request = None
        self._prefetched_request = None
        self._current_obs = None
        self._current_protocol_obs = None

        self._events = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._connection_counter = 0
        self._active_ws = None
        self._waiting_responses = set()
        self._server = None
        self._server_thread = None

        if not self.fake_env:
            self._start_server()

    @staticmethod
    def _parse_bind(url):
        parsed = urlparse(url)
        if parsed.scheme != "ws":
            raise ValueError("POLICY_SERVER_URL must use ws://")
        if parsed.port is None:
            raise ValueError("POLICY_SERVER_URL must include a port")
        return parsed.hostname or "0.0.0.0", parsed.port

    def _start_server(self):
        host, port = self._parse_bind(self.server_url)
        self._server = websockets.sync.server.serve(
            self._handle_connection,
            host,
            port,
            compression=None,
            max_size=None,
        )
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="DroidPolicyServer",
            daemon=True,
        )
        self._server_thread.start()
        print(f"[DROID] Policy server listening on ws://{host}:{port}")

    def _server_metadata(self):
        return {
            "server": "hil-serl",
            "protocol": "droid-policy-v1",
            "image_resolution": [self.image_size, self.image_size],
            "action_shape": [1, 7],
            "action_space": "cartesian_velocity",
            "policy_action_frame": "eef",
            "wire_action_frame": "base",
            "action_layout": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper_position"],
            "policy_translation_delta_scale_m": self.policy_translation_delta_scale,
            "policy_rotation_delta_scale_rad": self.policy_rotation_delta_scale,
            "translation_delta_scale_m": self.translation_delta_scale,
            "rotation_delta_scale_rad": self.rotation_delta_scale,
            "policy_to_droid_scale": self.policy_to_droid_scale.astype(np.float32).tolist(),
            "control_hz": self.hz,
            "control_period_ms": 1000.0 / self.hz,
            "exec_horizon": 1,
        }

    def _handle_connection(self, ws):
        with self._lock:
            self._connection_counter += 1
            connection_id = self._connection_counter
            previous_ws = self._active_ws
            self._active_ws = ws
        if previous_ws is not None and previous_ws is not ws:
            try:
                previous_ws.close()
            except Exception:
                pass

        print(f"[DROID] Client connected: {ws.remote_address}")
        try:
            ws.send(pack_message(self._server_metadata()))
            for payload in ws:
                if isinstance(payload, str):
                    continue
                observation = unpack_message(payload)
                if not isinstance(observation, dict):
                    raise ValueError(
                        f"DROID observation must be a dict, got {type(observation).__name__}"
                    )
                endpoint = observation.get("endpoint", "action")
                if endpoint != "action":
                    raise ValueError(f"Unsupported DROID endpoint: {endpoint!r}")
                session_id = str(observation.get("session_id", f"connection-{connection_id}"))
                response_queue = queue.Queue(maxsize=1)
                request = _PolicyRequest(
                    connection_id=connection_id,
                    session_id=session_id,
                    observation=observation,
                    response=response_queue,
                    received_at=time.perf_counter(),
                )
                with self._lock:
                    self._waiting_responses.add(response_queue)
                self._events.put(request)
                response = response_queue.get()
                with self._lock:
                    self._waiting_responses.discard(response_queue)
                if isinstance(response, _StopServer):
                    break
                ws.send(pack_message(response))
        except Exception as exc:
            if not self._stop.is_set():
                print(f"[DROID] Client connection ended: {exc}")
                # DROID's client treats text frames as server-side error
                # details. Send the traceback before closing when possible.
                try:
                    ws.send(traceback.format_exc())
                except Exception:
                    pass
        finally:
            with self._lock:
                if self._active_ws is ws:
                    self._active_ws = None
            self._events.put(_ConnectionClosed(connection_id))
            try:
                ws.close()
            except Exception:
                pass
            print("[DROID] Client disconnected")

    @staticmethod
    def _require_vector(observation, keys, size):
        for key in keys:
            if key in observation:
                value = np.asarray(observation[key], dtype=np.float32).reshape(-1)
                if value.shape != (size,):
                    raise ValueError(f"{key} must have shape ({size},), got {value.shape}")
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"{key} contains non-finite values")
                return value
        raise KeyError(f"DROID observation is missing all aliases: {keys}")

    @staticmethod
    def _optional_vector(observation, keys, size):
        """Read an optional numeric vector; return None when no alias exists.

        Present-but-invalid values (wrong shape, non-finite) still raise so a
        partially upgraded backend cannot silently degrade the observation.
        """
        for key in keys:
            if key in observation:
                value = np.asarray(observation[key], dtype=np.float32).reshape(-1)
                if value.shape != (size,):
                    raise ValueError(f"{key} must have shape ({size},), got {value.shape}")
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"{key} contains non-finite values")
                return value
        return None

    def _image(self, observation, wire_key):
        aliases = (wire_key, wire_key.replace("observation/", "video."))
        image = None
        for key in aliases:
            if key in observation:
                image = np.asarray(observation[key])
                break
        if image is None:
            raise KeyError(f"DROID observation is missing image {wire_key!r}")
        if image.ndim != 3 or image.shape[-1] not in (3, 4):
            raise ValueError(f"{wire_key} must be HxWx3/4, got {image.shape}")
        if image.shape[-1] == 4:
            image = image[..., :3]
        image = image.astype(np.uint8, copy=False)
        if image.shape[:2] != (self.image_size, self.image_size):
            image = cv2.resize(image, (self.image_size, self.image_size))
        if image.size == 0 or int(image.max()) == 0:
            raise ValueError(f"{wire_key} is empty or all black")
        return np.ascontiguousarray(image)

    @staticmethod
    def _limit_unit_norm(vector):
        vector = np.asarray(vector, dtype=np.float64)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1.0 else vector

    def _relative_cartesian_pose(self, pose):
        pose = np.asarray(pose, dtype=np.float64)
        if not self.relative_pose or self._reset_pose is None:
            return pose.astype(np.float32)
        reset = self._reset_pose
        reset_rotation = Rotation.from_euler("xyz", reset[3:])
        rotation = Rotation.from_euler("xyz", pose[3:])
        relative_position = reset_rotation.inv().apply(pose[:3] - reset[:3])
        relative_euler = (reset_rotation.inv() * rotation).as_euler("xyz")
        return np.concatenate([relative_position, relative_euler]).astype(np.float32)

    def _construct_obs(self, protocol_obs):
        pose = self._require_vector(
            protocol_obs,
            ("observation/cartesian_position", "state.cartesian_position"),
            6,
        )
        gripper = self._require_vector(
            protocol_obs,
            ("observation/gripper_position", "state.gripper_position"),
            1,
        )
        wrench = self._require_vector(
            protocol_obs,
            (
                "observation/force_torque",
                "observation/force_torque_wrench",
                "state.force_torque",
            ),
            6,
        )
        # Measured TCP velocity from the updated DROID stack: base-frame
        # [v (m/s), w (rad/s)] at the same EE reference point as pose. Rotate
        # both components into the current EE frame, matching upstream
        # HIL-SERL's RelativeFrame convention (velocity lives in the EE
        # frame, unlike relative pose which uses the reset frame). Older
        # backends omit both wire keys; the wire protocol does not fabricate
        # zeros, so this local fallback is the explicit missing-data policy.
        tcp_vel_base = self._optional_vector(
            protocol_obs,
            ("observation/tcp_vel", "state.tcp_vel"),
            6,
        )
        if tcp_vel_base is not None:
            rotation_base_ee = Rotation.from_euler("xyz", pose[3:])
            tcp_vel = np.concatenate(
                [
                    rotation_base_ee.inv().apply(tcp_vel_base[:3].astype(np.float64)),
                    rotation_base_ee.inv().apply(tcp_vel_base[3:].astype(np.float64)),
                ]
            ).astype(np.float32)
        else:
            tcp_vel = np.zeros(6, dtype=np.float32)
        images = {
            name: self._image(protocol_obs, wire_key)
            for name, wire_key in self.camera_mapping.items()
        }
        self.curr_cartesian_position = pose.astype(np.float64)
        self.curr_gripper_position = float(np.clip(gripper[0], 0.0, 1.0))
        self.last_state = protocol_obs
        return {
            "state": {
                "tcp_pose": self._relative_cartesian_pose(pose),
                "tcp_vel": tcp_vel,
                "tcp_force": wrench[:3].astype(np.float32),
                "tcp_torque": wrench[3:].astype(np.float32),
                "gripper_pose": np.array([self.curr_gripper_position], dtype=np.float32),
            },
            "images": images,
        }

    def _hil_mode(self, protocol_obs):
        value = protocol_obs.get("observation/hil_mode_code", np.zeros(1, dtype=np.float32))
        value = np.asarray(value).reshape(-1)
        if value.size != 1:
            raise ValueError(
                f"observation/hil_mode_code must have shape (1,), got {value.shape}"
            )
        return int(value[0] >= 0.5)

    def _hil_action_label(self, protocol_obs):
        """Read the same-step label; (None, None) means a legacy client."""
        delta = self._optional_vector(
            protocol_obs, ("observation/hil_action", "hil_action"), 6
        )
        valid = self._optional_vector(
            protocol_obs, ("observation/hil_action_valid", "hil_action_valid"), 1
        )
        if delta is None and valid is None:
            return None, None
        if delta is None or valid is None:
            raise ValueError("DROID hil_action and hil_action_valid must be provided together")
        if valid[0] not in (0, 1):
            raise ValueError("DROID hil_action_valid must be boolean or 0/1")
        return delta.copy(), bool(valid[0])

    def _intervention_action(self, previous_protocol_obs, next_protocol_obs, hil_action):
        previous_pose = self._require_vector(
            previous_protocol_obs,
            ("observation/cartesian_position", "state.cartesian_position"),
            6,
        )
        previous_gripper = self._require_vector(
            previous_protocol_obs,
            ("observation/gripper_position", "state.gripper_position"),
            1,
        )[0]
        next_gripper = self._require_vector(
            next_protocol_obs,
            ("observation/gripper_position", "state.gripper_position"),
            1,
        )[0]

        # The label is an unscaled base-frame target error, not measured
        # motion. Match DROID _prepare_action's component clip, then the IK
        # solver's separate translation/rotation norm limits before changing
        # frames. The angular label is already a rotation vector.
        normalized_base = np.clip(
            np.asarray(hil_action, dtype=np.float64) / self.droid_action_scale,
            -1.0,
            1.0,
        )
        normalized_base[:3] = self._limit_unit_norm(normalized_base[:3])
        normalized_base[3:] = self._limit_unit_norm(normalized_base[3:])
        delta = normalized_base * self.droid_action_scale
        previous_rotation = Rotation.from_euler("xyz", previous_pose[3:])
        action = np.empty(7, dtype=np.float32)
        # DROID reports pose in the base frame, while HIL-SERL stores body/EEF
        # actions. Use the orientation at s_t for the inverse frame transform.
        base_to_eef = previous_rotation.inv()
        eef_delta = np.empty(6, dtype=np.float64)
        eef_delta[:3] = base_to_eef.apply(delta[:3])
        eef_delta[3:] = base_to_eef.apply(delta[3:])
        # Human targets may exceed the smaller learned action range. Preserve
        # the existing bounded replay contract; the raw label remains in info.
        action[:6] = np.clip(eef_delta / self.action_scale, -1.0, 1.0).astype(
            np.float32
        )
        # hil_action has no gripper target. Only this component still uses
        # measured motion, with the original open/hold/close deadband.
        gripper_delta = float(next_gripper - previous_gripper)
        if gripper_delta > self.gripper_motion_deadband:
            action[6] = -1.0  # DROID position increased: close.
        elif gripper_delta < -self.gripper_motion_deadband:
            action[6] = 1.0  # DROID position decreased: open.
        else:
            action[6] = 0.0
        return action

    def _wire_action(self, policy_action):
        policy_action = np.asarray(policy_action, dtype=np.float64).reshape(-1)
        if policy_action.shape != (7,):
            raise ValueError(
                f"HIL-SERL action must have shape (7,), got {policy_action.shape}"
            )
        if not np.all(np.isfinite(policy_action)):
            raise ValueError("HIL-SERL action contains non-finite values")
        policy_action = np.clip(policy_action, -1.0, 1.0)
        rotation = Rotation.from_euler("xyz", self.curr_cartesian_position[3:])

        # Map normalized HIL-SERL EEF action -> physical EEF delta -> physical
        # base delta -> normalized DROID base-frame command.
        eef_delta = policy_action[:6] * self.action_scale
        base_delta = np.empty(6, dtype=np.float64)
        base_delta[:3] = rotation.apply(eef_delta[:3])
        base_delta[3:] = rotation.apply(eef_delta[3:])
        normalized_base = base_delta / self.droid_action_scale

        wire_action = np.empty(7, dtype=np.float32)
        wire_action[:3] = self._limit_unit_norm(normalized_base[:3]).astype(np.float32)
        wire_action[3:6] = self._limit_unit_norm(normalized_base[3:]).astype(np.float32)

        # If custom scales ever trigger DROID's group-norm limit, transform the
        # command actually sent back to the EEF policy frame for replay.
        executed_base_delta = wire_action[:6] * self.droid_action_scale
        executed_eef_delta = np.empty(6, dtype=np.float64)
        executed_eef_delta[:3] = rotation.inv().apply(executed_base_delta[:3])
        executed_eef_delta[3:] = rotation.inv().apply(executed_base_delta[3:])
        executed_policy_action = np.empty(7, dtype=np.float32)
        executed_policy_action[:6] = (executed_eef_delta / self.action_scale).astype(
            np.float32
        )

        gripper_command = discretize_gripper_command(policy_action[6], deadband=0.0)
        executed_policy_action[6] = np.float32(gripper_command)
        if gripper_command < 0:
            wire_action[6] = 1.0  # close target
        elif gripper_command > 0:
            wire_action[6] = 0.0  # open target
        else:
            wire_action[6] = np.float32(self.curr_gripper_position)
        return wire_action, executed_policy_action

    def _respond(self, request, policy_action):
        wire_action, executed_policy_action = self._wire_action(policy_action)
        infer_ms = (time.perf_counter() - request.received_at) * 1000.0
        period_ms = 1000.0 / self.hz
        if infer_ms > period_ms:
            print(
                f"[DROID] Policy response missed the {period_ms:.1f} ms "
                f"server-side deadline: {infer_ms:.1f} ms"
            )
        request.response.put(
            {
                "actions": wire_action[None, :],
                "server_timing": {
                    "request_to_action_ms": float(infer_ms),
                    "control_period_ms": float(period_ms),
                    # Upper bound before client deserialization, action
                    # submission, logging, and other robot-side overhead.
                    "pre_client_budget_remaining_ms": float(
                        max(0.0, period_ms - infer_ms)
                    ),
                },
            }
        )
        return wire_action, executed_policy_action

    def _next_request(self, current=None):
        if self._prefetched_request is not None:
            request = self._prefetched_request
            self._prefetched_request = None
            return request, False
        while not self._stop.is_set():
            event = self._events.get()
            if isinstance(event, _PolicyRequest):
                if current is None:
                    return event, False
                same_episode = (
                    event.connection_id == current.connection_id
                    and event.session_id == current.session_id
                )
                if same_episode:
                    return event, False
                self._prefetched_request = event
                return None, True
            if isinstance(event, _ConnectionClosed):
                if current is not None and event.connection_id == current.connection_id:
                    return None, True
                continue
            if isinstance(event, _StopServer):
                break
        raise RuntimeError("DROID policy server has been closed")

    def reset(self, **kwargs):
        options = kwargs.get("options") or {}
        if options.get("reuse_pending_request") and self._current_request is not None:
            # A keyboard-ended episode leaves the next observation awaiting
            # its action. Rebase at the latest reset frame without deadlocking
            # by waiting for a request that DROID cannot send yet.
            request = self._current_request
        else:
            request, _ = self._next_request(current=None)
        self._current_request = request
        self._current_protocol_obs = request.observation
        initial_pose = self._require_vector(
            request.observation,
            ("observation/cartesian_position", "state.cartesian_position"),
            6,
        )
        self._reset_pose = initial_pose.astype(np.float64)
        self.curr_path_length = 0
        self._current_obs = self._construct_obs(request.observation)
        return copy.deepcopy(self._current_obs), {
            "succeed": False,
            "session_id": request.session_id,
            "hil_mode_code": self._hil_mode(request.observation),
        }

    def step(self, action):
        if self._current_request is None:
            raise RuntimeError("reset() must receive a DROID observation before step()")
        current_request = self._current_request
        current_protocol_obs = self._current_protocol_obs
        # obs_t labels action_t, whereas hil_mode_code in obs_t labels t-1.
        # Capture/validate before replying and keep this label across the wait.
        hil_action, hil_action_valid = self._hil_action_label(current_protocol_obs)
        wire_action, executed_policy_action = self._respond(current_request, action)
        next_request, boundary = self._next_request(current=current_request)
        self.curr_path_length += 1

        if boundary:
            info = {
                "succeed": False,
                "session_id": current_request.session_id,
                "transition_valid": False,
                "termination_reason": "droid_session_ended",
                "policy_wire_action": wire_action,
                "executed_policy_action": executed_policy_action,
            }
            self._current_request = None
            return copy.deepcopy(self._current_obs), 0, True, False, info

        next_protocol_obs = next_request.observation
        next_obs = self._construct_obs(next_protocol_obs)
        hil_mode_code = self._hil_mode(next_protocol_obs)
        info = {
            "succeed": False,
            "session_id": next_request.session_id,
            "transition_valid": True,
            "hil_mode_code": hil_mode_code,
            "hil_action_valid": hil_action_valid,
            "policy_wire_action": wire_action,
            "executed_policy_action": executed_policy_action,
        }
        if hil_action is not None:
            info["hil_action"] = hil_action
        if hil_action_valid:
            info["intervene_action"] = self._intervention_action(
                current_protocol_obs, next_protocol_obs, hil_action
            )
        elif hil_action_valid is None and hil_mode_code:
            # A legacy HIL step has no command label. Do not substitute pose
            # differences or store the policy action that DROID overrode.
            info["transition_valid"] = False
            info["transition_invalid_reason"] = "missing_hil_action"

        self._current_request = next_request
        self._current_protocol_obs = next_protocol_obs
        self._current_obs = next_obs
        # DROID owns episode timing and lifecycle. A connection/session boundary
        # is the authoritative terminal signal; the local step horizon is
        # enforced by DroidLocalHorizonWrapper above KeyboardSignalWrapper.
        return copy.deepcopy(next_obs), 0, False, False, info

    def close(self):
        if self._stop.is_set():
            return
        self._stop.set()
        with self._lock:
            waiting = list(self._waiting_responses)
            ws = self._active_ws
        for response in waiting:
            try:
                response.put_nowait(_StopServer())
            except queue.Full:
                pass
        self._events.put(_StopServer())
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if self._server is not None:
            self._server.shutdown()
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)


class DroidLocalHorizonWrapper(gym.Wrapper):
    """Terminate an episode after ``max_episode_length`` steps.

    DROID owns the robot-side session lifecycle, but a local horizon is still
    needed as the timeout backstop: without it an episode that never triggers
    the classifier, Space, or Shift runs indefinitely. The timeout step is a
    normal transition that ends with done=True and no bootstrap, matching the
    legacy Franka wrapper (``curr_path_length >= max_episode_length``) and the
    historical demo-data semantics.

    This wrapper MUST be applied above KeyboardSignalWrapper: the terminal
    signal must originate from this layer so KeyboardSignalWrapper._boundary
    stays False and its reset pump keeps answering the pending DROID request
    with zero actions. Below KeyboardSignalWrapper the termination would set
    _boundary=True and the pump would block in reset() waiting for a request
    that DROID cannot send until the pending one is answered (deadlock).
    """

    def __init__(self, env, max_episode_length):
        super().__init__(env)
        self.max_episode_length = int(max_episode_length)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if (
            not terminated
            and not truncated
            and self.max_episode_length > 0
            and getattr(self.env.unwrapped, "curr_path_length", 0)
            >= self.max_episode_length
        ):
            terminated = True
            info["local_horizon_reached"] = True
            info["termination_reason"] = "local_horizon_reached"
        return observation, reward, terminated, truncated, info


class DroidGripperPenaltyWrapper(gym.Wrapper):
    """Apply HIL-SERL's one-off gripper target switch penalty."""

    def __init__(self, env, penalty=-0.02):
        super().__init__(env)
        self.penalty = float(penalty)
        self.commanded_state = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        # DROID: 0=open, 1=closed. Internal policy: +1=open, -1=close.
        gripper_position = float(self.env.unwrapped.curr_gripper_position)
        self.commanded_state = -1 if gripper_position >= 0.5 else 1
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        effective = np.asarray(info.get("intervene_action", action)).reshape(-1)
        command = discretize_gripper_command(effective[-1], deadband=0.0)
        target = self.commanded_state if command == 0 else command
        switched = target != self.commanded_state
        self.commanded_state = target
        grasp_penalty = self.penalty if switched else 0.0
        info["grasp_penalty"] = grasp_penalty
        return observation, reward, terminated, truncated, info


class DroidRewardClassifierWrapper(gym.Wrapper):
    """Classifier OR manual success; mark failure takes precedence."""

    def __init__(self, env, reward_classifier_func):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.episode_succeeded = False

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.episode_succeeded = False
        info["succeed"] = False
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if terminated and not info.get("succeed", False):
            return observation, reward, terminated, truncated, info
        if info.get("transition_valid", True):
            classified_success = bool(self.reward_classifier_func(observation))
            reward = int(classified_success or info.get("reward", 0) == 1)
            self.episode_succeeded = bool(reward)
            terminated = terminated or bool(reward)
            info["bootstrap_mask"] = 0.0 if terminated else 1.0
        else:
            self.episode_succeeded = bool(info.get("succeed", False))
        info["succeed"] = self.episode_succeeded
        return observation, reward, terminated, truncated, info
