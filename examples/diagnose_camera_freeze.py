#!/usr/bin/env python3
"""Run the formal hil-serl communication path and diagnose camera freezes.

The environment, WebSocket endpoints, camera mapping, decode/cache logic,
settle delay, control-period guard, human-intervention wrapper, observation
wrapper, chunking wrapper, and gripper-penalty wrapper all come from the demo
task's ``TrainConfig``.  In policy mode the test sends a zero action; in human
follow mode it passively observes teleoperation.  It correlates each camera
sample with the first six absolute robot joint positions and runs for 60 seconds
by default.

Usage (run from the repository root with the hilserl conda environment):

    conda run -n hilserl python examples/diagnose_camera_freeze.py

The formal configuration uses WebSocket server mode, so start ``ws_bridge.py``
as usual.  Do not run the actor at the same time because both processes use the
same local ports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for dependency_root in (REPO_ROOT / "examples", REPO_ROOT / "serl_launcher"):
    dependency_path = str(dependency_root)
    if dependency_path not in sys.path:
        sys.path.insert(0, dependency_path)


class TestDurationExpired(BaseException):
    """Raised by the wall-clock watchdog, including inside WS retry loops."""


@dataclass
class RepeatEvent:
    kind: str
    start_s: float
    end_s: float
    duration_s: float
    repeat_intervals: int
    arm_moving_intervals: int


@dataclass
class RepeatRun:
    kind: str
    threshold_s: float
    start_s: Optional[float] = None
    repeat_intervals: int = 0
    max_duration_s: float = 0.0
    total_repeat_intervals: int = 0
    arm_moving_intervals: int = 0
    total_arm_moving_repeat_intervals: int = 0
    alerted: bool = False
    events: List[RepeatEvent] = field(default_factory=list)

    def update(
        self,
        repeated: bool,
        previous_s: Optional[float],
        current_s: float,
        arm_moving: bool = False,
    ) -> Tuple[float, bool]:
        alert_now = False
        if repeated and previous_s is not None:
            if self.start_s is None:
                self.start_s = previous_s
                self.repeat_intervals = 0
                self.arm_moving_intervals = 0
                self.alerted = False
            self.repeat_intervals += 1
            self.total_repeat_intervals += 1
            if arm_moving:
                self.arm_moving_intervals += 1
                self.total_arm_moving_repeat_intervals += 1
            duration = current_s - self.start_s
            self.max_duration_s = max(self.max_duration_s, duration)
            if duration >= self.threshold_s and not self.alerted:
                self.alerted = True
                alert_now = True
            return duration, alert_now

        self.finish(current_s)
        return 0.0, False

    def finish(self, end_s: float) -> None:
        if self.start_s is None:
            return
        duration = max(0.0, end_s - self.start_s)
        self.max_duration_s = max(self.max_duration_s, duration)
        self.events.append(
            RepeatEvent(
                kind=self.kind,
                start_s=self.start_s,
                end_s=end_s,
                duration_s=duration,
                repeat_intervals=self.repeat_intervals,
                arm_moving_intervals=self.arm_moving_intervals,
            )
        )
        self.start_s = None
        self.repeat_intervals = 0
        self.arm_moving_intervals = 0
        self.alerted = False

    def significant_events(self) -> List[RepeatEvent]:
        return [event for event in self.events if event.duration_s >= self.threshold_s]


def _hash_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def payload_hash(payload: Any) -> Optional[str]:
    if payload is None:
        return None
    if isinstance(payload, str):
        return _hash_bytes(payload.encode("utf-8"))
    if isinstance(payload, bytes):
        return _hash_bytes(payload)
    if isinstance(payload, np.ndarray):
        return _hash_bytes(np.ascontiguousarray(payload).tobytes())
    return _hash_bytes(repr(payload).encode("utf-8"))


def latest_frame(observation: Dict[str, Any], camera: str) -> Optional[np.ndarray]:
    if camera not in observation:
        return None
    frame = np.asarray(observation[camera])
    while frame.ndim > 3:
        frame = frame[-1]
    if frame.ndim != 3 or frame.shape[-1] != 3:
        return None
    return np.ascontiguousarray(frame, dtype=np.uint8)


@dataclass
class CameraMonitor:
    name: str
    server_key: str
    freeze_threshold_s: float
    near_mae_threshold: float
    near_changed_ratio_threshold: float
    changed_pixel_threshold: int
    previous_frame: Optional[np.ndarray] = None
    previous_frame_hash: Optional[str] = None
    previous_raw_hash: Optional[str] = None
    previous_s: Optional[float] = None
    samples: int = 0
    missing_processed: int = 0
    missing_raw: int = 0
    invalid_raw: int = 0
    raw_status_counts: Dict[str, int] = field(default_factory=dict)
    exact_run: RepeatRun = field(init=False)
    near_run: RepeatRun = field(init=False)
    raw_run: RepeatRun = field(init=False)

    def __post_init__(self) -> None:
        self.exact_run = RepeatRun("decoded_exact", self.freeze_threshold_s)
        self.near_run = RepeatRun("decoded_near", self.freeze_threshold_s)
        self.raw_run = RepeatRun("raw_payload_exact", self.freeze_threshold_s)

    def update(
        self,
        frame: Optional[np.ndarray],
        raw_payload: Any,
        raw_status: str,
        elapsed_s: float,
        arm_moving: bool,
    ) -> Tuple[Dict[str, Any], List[str]]:
        self.samples += 1
        self.raw_status_counts[raw_status] = self.raw_status_counts.get(raw_status, 0) + 1
        if raw_status == "missing":
            self.missing_raw += 1
        elif raw_status != "valid":
            self.invalid_raw += 1

        current_raw_hash = payload_hash(raw_payload)
        raw_same = (
            current_raw_hash is not None
            and self.previous_raw_hash is not None
            and current_raw_hash == self.previous_raw_hash
        )
        raw_run_s, raw_alert = self.raw_run.update(
            raw_same, self.previous_s, elapsed_s, arm_moving=arm_moving
        )

        metrics: Dict[str, Any] = {
            "raw_status": raw_status,
            "raw_hash": current_raw_hash or "",
            "raw_same": int(raw_same),
            "raw_repeat_s": raw_run_s,
            "frame_hash": "",
            "exact_same": 0,
            "near_same": 0,
            "mae": "",
            "changed_ratio": "",
            "exact_repeat_s": 0.0,
            "near_repeat_s": 0.0,
        }
        alerts: List[str] = []

        if frame is None:
            self.missing_processed += 1
            self.exact_run.update(False, self.previous_s, elapsed_s)
            self.near_run.update(False, self.previous_s, elapsed_s)
        else:
            current_frame_hash = _hash_bytes(frame.tobytes())
            exact_same = (
                self.previous_frame_hash is not None
                and current_frame_hash == self.previous_frame_hash
            )

            mae: Optional[float] = None
            changed_ratio: Optional[float] = None
            near_same = False
            if self.previous_frame is not None and self.previous_frame.shape == frame.shape:
                difference = np.abs(
                    frame.astype(np.int16) - self.previous_frame.astype(np.int16)
                )
                mae = float(difference.mean())
                changed_ratio = float(
                    np.mean(np.any(difference > self.changed_pixel_threshold, axis=-1))
                )
                near_same = (
                    mae <= self.near_mae_threshold
                    and changed_ratio <= self.near_changed_ratio_threshold
                )

            exact_run_s, exact_alert = self.exact_run.update(
                exact_same,
                self.previous_s,
                elapsed_s,
                arm_moving=arm_moving,
            )
            near_run_s, near_alert = self.near_run.update(
                near_same,
                self.previous_s,
                elapsed_s,
                arm_moving=arm_moving,
            )
            metrics.update(
                {
                    "frame_hash": current_frame_hash,
                    "exact_same": int(exact_same),
                    "near_same": int(near_same),
                    "mae": "" if mae is None else mae,
                    "changed_ratio": "" if changed_ratio is None else changed_ratio,
                    "exact_repeat_s": exact_run_s,
                    "near_repeat_s": near_run_s,
                }
            )
            self.previous_frame = frame.copy()
            self.previous_frame_hash = current_frame_hash

            if exact_alert:
                alerts.append(
                    f"{self.name}: decoded frame exact-repeat {exact_run_s:.2f}s"
                )
            if near_alert and not exact_alert:
                alerts.append(
                    f"{self.name}: decoded frame near-static {near_run_s:.2f}s "
                    f"(MAE={mae:.4f}, changed={changed_ratio:.4%})"
                )

        if raw_alert:
            alerts.append(
                f"{self.name}: raw camera payload exact-repeat {raw_run_s:.2f}s"
            )

        self.previous_raw_hash = current_raw_hash
        self.previous_s = elapsed_s
        return metrics, alerts

    def finish(self, elapsed_s: float) -> None:
        self.exact_run.finish(elapsed_s)
        self.near_run.finish(elapsed_s)
        self.raw_run.finish(elapsed_s)

    def summary(self) -> Dict[str, Any]:
        denominator = max(self.samples - 1, 1)

        def summarize_run(run: RepeatRun) -> Dict[str, Any]:
            events = run.significant_events()
            return {
                "repeat_intervals": run.total_repeat_intervals,
                "repeat_rate": run.total_repeat_intervals / denominator,
                "arm_moving_repeat_intervals": (
                    run.total_arm_moving_repeat_intervals
                ),
                "max_duration_s": run.max_duration_s,
                "events_over_threshold": [event.__dict__ for event in events],
            }

        return {
            "samples": self.samples,
            "missing_processed": self.missing_processed,
            "missing_raw": self.missing_raw,
            "invalid_raw": self.invalid_raw,
            "raw_status_counts": self.raw_status_counts,
            "decoded_exact": summarize_run(self.exact_run),
            "decoded_near": summarize_run(self.near_run),
            "raw_payload_exact": summarize_run(self.raw_run),
        }


@dataclass
class ArmPoseMonitor:
    """Track absolute arm joint pose from the same raw state as each image."""

    motion_threshold_rad: float
    joint_count: int = 6
    previous_pose: Optional[np.ndarray] = None
    first_pose: Optional[np.ndarray] = None
    latest_pose: Optional[np.ndarray] = None
    joint_min: Optional[np.ndarray] = None
    joint_max: Optional[np.ndarray] = None
    samples: int = 0
    valid_samples: int = 0
    moving_intervals: int = 0
    total_path_l2_rad: float = 0.0
    delta_l2_values: List[float] = field(default_factory=list)
    delta_max_values: List[float] = field(default_factory=list)
    status_counts: Dict[str, int] = field(default_factory=dict)

    def update(self, raw_state: Dict[str, Any]) -> Dict[str, Any]:
        self.samples += 1
        status = "valid"
        pose: Optional[np.ndarray] = None
        state_payload = raw_state.get("state")
        if not isinstance(state_payload, dict):
            status = "missing_state"
        elif "joint_positions" not in state_payload:
            status = "missing_joint_positions"
        else:
            try:
                all_joints = np.asarray(
                    state_payload["joint_positions"], dtype=np.float64
                ).reshape(-1)
                if all_joints.size < self.joint_count:
                    status = f"too_short_{all_joints.size}"
                elif not np.all(np.isfinite(all_joints[: self.joint_count])):
                    status = "non_finite"
                else:
                    # The robot protocol supplies seven joint values, but the
                    # formal task controls only the first six as arm joints.
                    # Excluding the last value prevents gripper motion from
                    # being mistaken for arm motion.
                    pose = all_joints[: self.joint_count].copy()
            except (TypeError, ValueError):
                status = "invalid_joint_positions"

        self.status_counts[status] = self.status_counts.get(status, 0) + 1
        metrics: Dict[str, Any] = {
            "pose_status": status,
            "pose_valid": int(pose is not None),
            "delta_l2_rad": "",
            "delta_max_rad": "",
            "moving": 0,
        }
        for index in range(self.joint_count):
            metrics[f"joint_{index + 1}_rad"] = ""

        if pose is None:
            # Do not compare across a missing sample: that would turn a long
            # state gap into one apparently large single-frame movement.
            self.previous_pose = None
            return metrics

        self.valid_samples += 1
        for index, value in enumerate(pose):
            metrics[f"joint_{index + 1}_rad"] = float(value)

        if self.first_pose is None:
            self.first_pose = pose.copy()
            self.joint_min = pose.copy()
            self.joint_max = pose.copy()
        else:
            self.joint_min = np.minimum(self.joint_min, pose)
            self.joint_max = np.maximum(self.joint_max, pose)

        if self.previous_pose is not None:
            raw_delta = pose - self.previous_pose
            # Revolute joint encoders may wrap at +/-pi.  Use the shortest
            # angular distance so a wrap is not reported as a 2*pi movement.
            delta = np.arctan2(np.sin(raw_delta), np.cos(raw_delta))
            delta_l2 = float(np.linalg.norm(delta))
            delta_max = float(np.max(np.abs(delta)))
            moving = delta_max >= self.motion_threshold_rad
            self.delta_l2_values.append(delta_l2)
            self.delta_max_values.append(delta_max)
            self.total_path_l2_rad += delta_l2
            if moving:
                self.moving_intervals += 1
            metrics.update(
                {
                    "delta_l2_rad": delta_l2,
                    "delta_max_rad": delta_max,
                    "moving": int(moving),
                }
            )

        self.previous_pose = pose.copy()
        self.latest_pose = pose.copy()
        return metrics

    def summary(self) -> Dict[str, Any]:
        comparable_intervals = len(self.delta_max_values)
        if self.first_pose is None or self.latest_pose is None:
            net_l2_rad: Optional[float] = None
        else:
            net_l2_rad = float(np.linalg.norm(self.latest_pose - self.first_pose))
        if self.joint_min is None or self.joint_max is None:
            joint_range_rad: List[float] = []
        else:
            joint_range_rad = (self.joint_max - self.joint_min).tolist()
        return {
            "samples": self.samples,
            "valid_samples": self.valid_samples,
            "status_counts": self.status_counts,
            "joint_count": self.joint_count,
            "motion_threshold_rad": self.motion_threshold_rad,
            "comparable_intervals": comparable_intervals,
            "moving_intervals": self.moving_intervals,
            "moving_rate": (
                self.moving_intervals / comparable_intervals
                if comparable_intervals
                else 0.0
            ),
            "delta_l2_rad": percentile_summary(self.delta_l2_values),
            "delta_max_rad": percentile_summary(self.delta_max_values),
            "total_path_l2_rad": self.total_path_l2_rad,
            "net_l2_rad": net_l2_rad,
            "joint_range_rad": joint_range_rad,
        }


def percentile_summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def camera_verdict(
    summary: Dict[str, Any], arm_summary: Dict[str, Any]
) -> str:
    if summary["samples"] == 0:
        return "NO_DATA: no processed camera samples were collected"

    exact_events = summary["decoded_exact"]["events_over_threshold"]
    near_events = summary["decoded_near"]["events_over_threshold"]
    raw_events = summary["raw_payload_exact"]["events_over_threshold"]
    exact_during_motion = any(
        event.get("arm_moving_intervals", 0) > 0 for event in exact_events
    )
    near_during_motion = any(
        event.get("arm_moving_intervals", 0) > 0 for event in near_events
    )
    raw_during_motion = any(
        event.get("arm_moving_intervals", 0) > 0 for event in raw_events
    )

    if summary["missing_raw"] or summary["invalid_raw"]:
        return (
            "RAW_INVALID_OR_MISSING: the formal wrapper may have returned its "
            "last-valid cached frame; inspect raw_status and timestamps"
        )
    if exact_events and raw_events:
        if exact_during_motion and raw_during_motion:
            return (
                "UPSTREAM_REPEAT_DURING_ARM_MOTION: raw payload and decoded "
                "pixels repeated while the measured arm pose changed; this "
                "strongly indicates a camera acquisition/publisher freeze"
            )
        if arm_summary["moving_intervals"] == 0:
            return (
                "UPSTREAM_REPEAT_ARM_STATIONARY: raw payload and decoded "
                "pixels repeated, but the measured arm pose never crossed "
                "the motion threshold; camera freeze versus a static scene "
                "cannot be separated using arm motion in this run"
            )
        return (
            "UPSTREAM_REPEAT_OUTSIDE_ARM_MOTION: raw payload and decoded "
            "pixels repeated, but not during a measured moving interval; "
            "inspect the event timestamps before attributing it to arm motion"
        )
    if exact_events:
        if exact_during_motion:
            return (
                "DECODED_REPEAT_DURING_ARM_MOTION: decoded pixels repeated "
                "while arm pose changed, but raw payload did not show the same "
                "event; inspect local decode/cache and raw timestamp alignment"
            )
        return (
            "DECODED_REPEAT_ONLY: decoded pixels froze while raw payload hashes "
            "changed; distinguish a truly static scene from local decode/cache"
        )
    if raw_events:
        return (
            "RAW_REPEAT_ONLY: encoded camera payload repeated but decoded-frame "
            "freeze threshold was not reached; inspect per-frame CSV timing"
        )
    if near_events:
        if near_during_motion:
            return (
                "NEAR_STATIC_DURING_ARM_MOTION: frames barely changed while "
                "arm pose crossed the movement threshold; inspect camera "
                "mount/view and use exact/raw events for freeze confirmation"
            )
        return (
            "NEAR_STATIC_ONLY: no exact duplicate freeze, but frames were nearly "
            "unchanged; repeat while visibly moving an object in this camera"
        )
    return "NO_CONFIRMED_FREEZE: no freeze event crossed the configured threshold"


def raw_camera_status(base_env: Any, payload: Any) -> str:
    if payload is None:
        return "missing"
    try:
        decoded = base_env._image_from_payload(payload)
    except Exception:
        return "decode_error"
    if decoded is None:
        return "decode_error"
    if decoded.size == 0:
        return "empty"
    if int(decoded.max()) == 0:
        return "black"
    return "valid"


def connection_snapshot(
    base_env: Any, camera_mapping: Dict[str, str]
) -> Dict[str, Any]:
    last_state = getattr(base_env, "last_state", None) or {}
    raw_images = last_state.get("images", {})
    decoded_cache = getattr(base_env, "_last_valid_images", {})
    arm_pose_ready = False
    robot_state = last_state.get("state")
    if isinstance(robot_state, dict) and "joint_positions" in robot_state:
        try:
            joints = np.asarray(
                robot_state["joint_positions"], dtype=np.float64
            ).reshape(-1)
            arm_pose_ready = joints.size >= 6 and bool(
                np.all(np.isfinite(joints[:6]))
            )
        except (TypeError, ValueError):
            pass
    return {
        "state_ws_connected": getattr(base_env, "ws_state", None) is not None,
        "action_ws_connected": getattr(base_env, "ws_action", None) is not None,
        "arm_pose_ready": arm_pose_ready,
        "raw_camera_seen": {
            camera: server_key in raw_images
            for camera, server_key in camera_mapping.items()
        },
        "decoded_camera_ready": {
            camera: camera in decoded_cache for camera in camera_mapping
        },
        "raw_image_keys": sorted(str(key) for key in raw_images.keys()),
        "follow_mode": last_state.get("follow_mode"),
    }


def save_alert_snapshot(
    snapshot_dir: Path,
    camera: str,
    elapsed_s: float,
    frame: Optional[np.ndarray],
) -> None:
    if frame is None:
        return
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    filename = snapshot_dir / f"{camera}_freeze_{elapsed_s:07.2f}s.png"
    cv2.imwrite(str(filename), frame[..., ::-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use the formal demo-task environment for a timed head/wrist camera "
            "freeze diagnostic."
        )
    )
    parser.add_argument("--duration", type=float, default=60.0, help="test seconds")
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=60.0,
        help="maximum seconds allowed for WS connection and initial valid frames",
    )
    parser.add_argument(
        "--freeze-threshold",
        type=float,
        default=0.5,
        help="seconds of repeated frames before an alert",
    )
    parser.add_argument(
        "--near-mae",
        type=float,
        default=0.5,
        help="maximum mean absolute pixel difference for near-static detection",
    )
    parser.add_argument(
        "--near-changed-ratio",
        type=float,
        default=0.01,
        help="maximum fraction of changed pixels for near-static detection",
    )
    parser.add_argument(
        "--changed-pixel-threshold",
        type=int,
        default=2,
        help="per-channel delta above which a pixel counts as changed",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=5.0,
        help="seconds between console progress reports",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=2.0,
        help="seconds between WS/camera connection status reports",
    )
    parser.add_argument(
        "--arm-motion-threshold-rad",
        type=float,
        default=0.002,
        help=(
            "maximum absolute change of any of the first six joint angles "
            "required to classify one sampled interval as arm movement"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="camera_freeze_logs",
        help="directory for CSV, JSON, and alert snapshots",
    )
    parser.add_argument(
        "--with-classifier",
        action="store_true",
        help=(
            "also load/run the reward classifier exactly like the formal actor; "
            "off by default to isolate communication and camera decode"
        ),
    )
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.connect_timeout <= 0:
        parser.error("--connect-timeout must be positive")
    if args.freeze_threshold <= 0:
        parser.error("--freeze-threshold must be positive")
    if args.status_interval <= 0:
        parser.error("--status-interval must be positive")
    if args.arm_motion_threshold_rad <= 0:
        parser.error("--arm-motion-threshold-rad must be positive")
    return args


def main() -> int:
    args = parse_args()

    # Delayed imports keep --help and synthetic unit tests lightweight.
    from gymnasium.wrappers.record_episode_statistics import (
        RecordEpisodeStatistics,
    )
    from experiments.demo.config import EnvConfig, TrainConfig

    config = TrainConfig()
    env_config = EnvConfig()
    camera_mapping = dict(env_config.CAMERA_MAPPING)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"camera_freeze_{timestamp}.csv"
    json_path = output_dir / f"camera_freeze_{timestamp}.json"
    snapshot_dir = output_dir / f"camera_freeze_{timestamp}_snapshots"

    print("=" * 78)
    print("hil-serl camera freeze diagnostic")
    print(f"duration             : {args.duration:.1f}s")
    print(f"initial connect limit: {args.connect_timeout:.1f}s")
    print(f"WS mode              : {env_config.WS_MODE}")
    print(f"state/action URLs     : {env_config.STATE_URL} / {env_config.ACTION_URL}")
    print(f"camera mapping        : {camera_mapping}")
    print(f"control rate          : {env_config.CONTROL_HZ} Hz")
    print(f"action settle delay   : {env_config.ACTION_SETTLE_DELAY:.3f}s")
    print(f"reuse follow state    : {env_config.REUSE_STATE_FOR_FOLLOW_MODE}")
    print(f"reward classifier     : {args.with_classifier}")
    print(
        "arm movement limit    : "
        f"{args.arm_motion_threshold_rad:.6f} rad max joint delta"
    )
    print(f"CSV                   : {csv_path}")
    print(
        "SAFETY                : policy mode sends zero arm/gripper action; "
        "follow_mode=0 is passive teleop observation"
    )
    print("NOTE                  : do not run the formal actor on the same ports")
    print(
        "TIP                   : in follow_mode=0, slowly move the arm through "
        "both camera views so pose and frames can be correlated"
    )
    print("=" * 78)

    monitors = {
        name: CameraMonitor(
            name=name,
            server_key=server_key,
            freeze_threshold_s=args.freeze_threshold,
            near_mae_threshold=args.near_mae,
            near_changed_ratio_threshold=args.near_changed_ratio,
            changed_pixel_threshold=args.changed_pixel_threshold,
        )
        for name, server_key in camera_mapping.items()
    }
    arm_monitor = ArmPoseMonitor(
        motion_threshold_rad=args.arm_motion_threshold_rad
    )

    fieldnames = [
        "wall_time",
        "elapsed_s",
        "sample",
        "episode",
        "episode_step",
        "step_ms",
        "recv_ms",
        "parse_ms",
        "payload_kb",
        "follow_mode",
        "intervened",
        "grasp_penalty",
        "state_ws_connected",
        "action_ws_connected",
        "arm_pose_status",
        "arm_pose_valid",
        "arm_joint_1_rad",
        "arm_joint_2_rad",
        "arm_joint_3_rad",
        "arm_joint_4_rad",
        "arm_joint_5_rad",
        "arm_joint_6_rad",
        "arm_delta_l2_rad",
        "arm_delta_max_rad",
        "arm_moving",
    ]
    camera_fields = [
        "raw_status",
        "raw_hash",
        "raw_same",
        "raw_repeat_s",
        "frame_hash",
        "exact_same",
        "near_same",
        "mae",
        "changed_ratio",
        "exact_repeat_s",
        "near_repeat_s",
    ]
    for camera in camera_mapping:
        fieldnames.extend(f"{camera}_{field}" for field in camera_fields)

    step_ms_values: List[float] = []
    recv_ms_values: List[float] = []
    parse_ms_values: List[float] = []
    payload_kb_values: List[float] = []
    sample_count = 0
    episode = 0
    episode_step = 0
    stop_reason = "duration_complete"
    env = None
    base_env = None
    start_monotonic: Optional[float] = None
    initialization_started = time.monotonic()
    phase = "initialization"
    status_stop = threading.Event()
    status_thread: Optional[threading.Thread] = None
    connection_history: Dict[str, Any] = {
        "state_connected_ever": False,
        "action_connected_ever": False,
        "state_first_connected_s": None,
        "action_first_connected_s": None,
        "arm_pose_seen_ever": False,
        "arm_pose_first_seen_s": None,
        "camera_raw_seen_ever": {camera: False for camera in camera_mapping},
        "camera_decoded_ready_ever": {camera: False for camera in camera_mapping},
        "camera_first_raw_s": {camera: None for camera in camera_mapping},
        "camera_first_decoded_s": {camera: None for camera in camera_mapping},
        "sampling_started": False,
    }
    final_connection_state: Dict[str, Any] = {}

    old_alarm_handler = signal.getsignal(signal.SIGALRM)

    def duration_alarm(_signum: int, _frame: Any) -> None:
        raise TestDurationExpired()

    try:
        signal.signal(signal.SIGALRM, duration_alarm)
        signal.setitimer(signal.ITIMER_REAL, args.connect_timeout)
        # classifier=False still uses the exact communication/observation wrapper
        # path; it only removes downstream neural inference from this diagnostic.
        env = config.get_environment(
            fake_env=False,
            save_video=False,
            classifier=args.with_classifier,
        )
        env = RecordEpisodeStatistics(env)
        base_env = env.unwrapped

        def observe_connection_state() -> Dict[str, Any]:
            snapshot = connection_snapshot(base_env, camera_mapping)
            since_start_s = time.monotonic() - initialization_started
            if snapshot["state_ws_connected"]:
                if not connection_history["state_connected_ever"]:
                    connection_history["state_first_connected_s"] = since_start_s
                connection_history["state_connected_ever"] = True
            if snapshot["action_ws_connected"]:
                if not connection_history["action_connected_ever"]:
                    connection_history["action_first_connected_s"] = since_start_s
                connection_history["action_connected_ever"] = True
            if snapshot["arm_pose_ready"]:
                if not connection_history["arm_pose_seen_ever"]:
                    connection_history["arm_pose_first_seen_s"] = since_start_s
                connection_history["arm_pose_seen_ever"] = True
            for camera in camera_mapping:
                if snapshot["raw_camera_seen"][camera]:
                    if not connection_history["camera_raw_seen_ever"][camera]:
                        connection_history["camera_first_raw_s"][camera] = since_start_s
                    connection_history["camera_raw_seen_ever"][camera] = True
                if snapshot["decoded_camera_ready"][camera]:
                    if not connection_history["camera_decoded_ready_ever"][camera]:
                        connection_history["camera_first_decoded_s"][camera] = since_start_s
                    connection_history["camera_decoded_ready_ever"][camera] = True
            return snapshot

        def status_reporter() -> None:
            last_signature = None
            last_print_time = 0.0
            while not status_stop.is_set():
                snapshot = observe_connection_state()
                signature = (
                    snapshot["state_ws_connected"],
                    snapshot["action_ws_connected"],
                    snapshot["arm_pose_ready"],
                    tuple(snapshot["raw_camera_seen"].items()),
                    tuple(snapshot["decoded_camera_ready"].items()),
                )
                now = time.monotonic()
                if (
                    signature != last_signature
                    or now - last_print_time >= args.status_interval
                ):
                    since_start_s = now - initialization_started
                    raw_status = ",".join(
                        f"{name}={'YES' if ready else 'NO'}"
                        for name, ready in snapshot["raw_camera_seen"].items()
                    )
                    decoded_status = ",".join(
                        f"{name}={'READY' if ready else 'WAIT'}"
                        for name, ready in snapshot["decoded_camera_ready"].items()
                    )
                    print(
                        f"[STATUS {phase} +{since_start_s:6.1f}s] "
                        f"state_ws={'CONNECTED' if snapshot['state_ws_connected'] else 'WAITING'} "
                        f"action_ws={'CONNECTED' if snapshot['action_ws_connected'] else 'WAITING'} "
                        f"arm_pose={'READY' if snapshot['arm_pose_ready'] else 'WAIT'} "
                        f"raw=[{raw_status}] decoded=[{decoded_status}] "
                        f"samples={sample_count}"
                    )
                    last_signature = signature
                    last_print_time = now
                status_stop.wait(0.2)

        status_thread = threading.Thread(
            target=status_reporter,
            name="camera-freeze-connection-status",
            daemon=True,
        )
        status_thread.start()

        print("[TEST] waiting for WS connections and initial valid camera frames...")
        observation, _ = env.reset()
        initial_snapshot = observe_connection_state()
        print(
            "[TEST] initial cameras ready; starting timed sampling | "
            f"state_ws={initial_snapshot['state_ws_connected']} "
            f"action_ws={initial_snapshot['action_ws_connected']} "
            f"arm_pose={initial_snapshot['arm_pose_ready']} "
            f"raw={initial_snapshot['raw_camera_seen']} "
            f"decoded={initial_snapshot['decoded_camera_ready']}"
        )

        start_monotonic = time.monotonic()
        phase = "sampling"
        connection_history["sampling_started"] = True
        last_report_s = 0.0
        signal.setitimer(signal.ITIMER_REAL, args.duration)

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            while True:
                step_started = time.monotonic()
                zero_action = np.zeros(env.action_space.shape, dtype=np.float32)
                observation, _reward, done, truncated, info = env.step(zero_action)
                now = time.monotonic()
                elapsed_s = now - start_monotonic
                step_ms = (now - step_started) * 1000.0

                sample_count += 1
                episode_step += 1
                detail = dict(getattr(base_env, "_last_read_detail", {}))
                recv_ms = float(detail.get("recv", 0.0)) * 1000.0
                parse_ms = float(detail.get("parse", 0.0)) * 1000.0
                payload_kb = float(detail.get("payload_kb", 0.0))
                raw_state = getattr(base_env, "last_state", None) or {}
                raw_images = raw_state.get("images", {})
                arm_metrics = arm_monitor.update(raw_state)
                arm_moving = bool(arm_metrics["moving"])

                step_ms_values.append(step_ms)
                recv_ms_values.append(recv_ms)
                parse_ms_values.append(parse_ms)
                payload_kb_values.append(payload_kb)

                row: Dict[str, Any] = {
                    "wall_time": datetime.now().isoformat(timespec="milliseconds"),
                    "elapsed_s": elapsed_s,
                    "sample": sample_count,
                    "episode": episode,
                    "episode_step": episode_step,
                    "step_ms": step_ms,
                    "recv_ms": recv_ms,
                    "parse_ms": parse_ms,
                    "payload_kb": payload_kb,
                    "follow_mode": raw_state.get("follow_mode", ""),
                    "intervened": int("intervene_action" in info),
                    "grasp_penalty": info.get("grasp_penalty", ""),
                    "state_ws_connected": int(
                        getattr(base_env, "ws_state", None) is not None
                    ),
                    "action_ws_connected": int(
                        getattr(base_env, "ws_action", None) is not None
                    ),
                }
                for key, value in arm_metrics.items():
                    row[f"arm_{key}"] = value

                for camera, server_key in camera_mapping.items():
                    frame = latest_frame(observation, camera)
                    raw_payload = raw_images.get(server_key)
                    status = raw_camera_status(base_env, raw_payload)
                    metrics, alerts = monitors[camera].update(
                        frame=frame,
                        raw_payload=raw_payload,
                        raw_status=status,
                        elapsed_s=elapsed_s,
                        arm_moving=arm_moving,
                    )
                    for key, value in metrics.items():
                        row[f"{camera}_{key}"] = value
                    for alert in alerts:
                        print(
                            f"[FREEZE {elapsed_s:7.2f}s] {alert} | "
                            f"arm={'MOVING' if arm_moving else 'still'} "
                            f"dq_max={arm_metrics['delta_max_rad'] or 0.0:.6f}rad"
                        )
                        save_alert_snapshot(snapshot_dir, camera, elapsed_s, frame)

                writer.writerow(row)
                csv_file.flush()

                if elapsed_s - last_report_s >= args.report_interval:
                    last_report_s = elapsed_s
                    rates = []
                    for camera, monitor in monitors.items():
                        rates.append(
                            f"{camera}: exact={monitor.exact_run.total_repeat_intervals}/"
                            f"{max(monitor.samples - 1, 0)} "
                            f"max={monitor.exact_run.max_duration_s:.2f}s"
                        )
                    print(
                        f"[TEST {elapsed_s:6.1f}s] samples={sample_count} "
                        f"step={step_ms:.1f}ms recv={recv_ms:.1f}ms "
                        f"payload={payload_kb:.1f}KB "
                        f"arm={'MOVING' if arm_moving else 'still'} "
                        f"dq_max={arm_metrics['delta_max_rad'] or 0.0:.5f}rad "
                        f"ws=state:{'UP' if getattr(base_env, 'ws_state', None) is not None else 'DOWN'}"
                        f"/action:{'UP' if getattr(base_env, 'ws_action', None) is not None else 'DOWN'}"
                        " | " + " | ".join(rates)
                    )

                if done or truncated:
                    episode += 1
                    episode_step = 0
                    observation, _ = env.reset()

    except TestDurationExpired:
        if phase == "initialization":
            stop_reason = "initialization_timeout"
            print(
                f"[TEST] initial WS/camera connection exceeded "
                f"{args.connect_timeout:.1f}s"
            )
        else:
            stop_reason = "duration_complete"
            print(f"[TEST] {args.duration:.1f}-second watchdog reached; stopping")
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        print("[TEST] interrupted by user")
    except BaseException as exc:
        stop_reason = f"error: {type(exc).__name__}: {exc}"
        print(f"[TEST] ERROR: {stop_reason}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_alarm_handler)
        if start_monotonic is None:
            elapsed_s = 0.0
        else:
            elapsed_s = time.monotonic() - start_monotonic
        for monitor in monitors.values():
            monitor.finish(elapsed_s)
        if base_env is not None:
            try:
                final_connection_state = observe_connection_state()
            except Exception:
                final_connection_state = connection_snapshot(base_env, camera_mapping)
        status_stop.set()
        if status_thread is not None:
            status_thread.join(timeout=1.0)
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    camera_summaries = {
        name: monitor.summary() for name, monitor in monitors.items()
    }
    arm_summary = arm_monitor.summary()
    for camera_summary in camera_summaries.values():
        camera_summary["verdict"] = camera_verdict(
            camera_summary, arm_summary
        )

    summary = {
        "stop_reason": stop_reason,
        "requested_duration_s": args.duration,
        "connect_timeout_s": args.connect_timeout,
        "measured_duration_s": elapsed_s,
        "samples": sample_count,
        "effective_hz": sample_count / elapsed_s if elapsed_s > 0 else 0.0,
        "test_phase": phase,
        "connection": {
            **connection_history,
            "final": final_connection_state,
        },
        "configuration": {
            "ws_mode": env_config.WS_MODE,
            "state_url": env_config.STATE_URL,
            "action_url": env_config.ACTION_URL,
            "camera_mapping": camera_mapping,
            "control_hz": env_config.CONTROL_HZ,
            "action_settle_delay_s": env_config.ACTION_SETTLE_DELAY,
            "reuse_state_for_follow_mode": env_config.REUSE_STATE_FOR_FOLLOW_MODE,
            "with_classifier": args.with_classifier,
            "zero_action": True,
            "follow_mode_zero_is_passive_teleop": True,
        },
        "thresholds": {
            "freeze_threshold_s": args.freeze_threshold,
            "near_mae": args.near_mae,
            "near_changed_ratio": args.near_changed_ratio,
            "changed_pixel_threshold": args.changed_pixel_threshold,
            "arm_motion_threshold_rad": args.arm_motion_threshold_rad,
        },
        "communication_ms": {
            "step": percentile_summary(step_ms_values),
            "recv": percentile_summary(recv_ms_values),
            "parse": percentile_summary(parse_ms_values),
            "payload_kb": percentile_summary(payload_kb_values),
        },
        "arm_pose": arm_summary,
        "cameras": camera_summaries,
    }
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("SUMMARY")
    print(
        f"stop={stop_reason} duration={elapsed_s:.2f}s samples={sample_count} "
        f"effective={summary['effective_hz']:.2f}Hz"
    )
    print(
        "connection: "
        f"state_ever={connection_history['state_connected_ever']} "
        f"action_ever={connection_history['action_connected_ever']} "
        f"arm_pose_ever={connection_history['arm_pose_seen_ever']} "
        f"raw_seen={connection_history['camera_raw_seen_ever']} "
        f"decoded_ready={connection_history['camera_decoded_ready_ever']} "
        f"sampling_started={connection_history['sampling_started']}"
    )
    arm_delta_max = arm_summary["delta_max_rad"]
    print(
        "arm pose: "
        f"valid={arm_summary['valid_samples']}/{arm_summary['samples']} "
        f"moving={arm_summary['moving_intervals']}/"
        f"{arm_summary['comparable_intervals']} "
        f"({arm_summary['moving_rate']:.1%}) "
        f"max_step={arm_delta_max.get('max', 0.0):.6f}rad "
        f"net={arm_summary['net_l2_rad'] if arm_summary['net_l2_rad'] is not None else 0.0:.6f}rad "
        f"path={arm_summary['total_path_l2_rad']:.6f}rad "
        f"status={arm_summary['status_counts']}"
    )
    for camera, camera_summary in summary["cameras"].items():
        exact = camera_summary["decoded_exact"]
        near = camera_summary["decoded_near"]
        raw = camera_summary["raw_payload_exact"]
        print(
            f"{camera:>5}: exact max={exact['max_duration_s']:.2f}s "
            f"events={len(exact['events_over_threshold'])} "
            f"moving_repeats={exact['arm_moving_repeat_intervals']}; "
            f"near max={near['max_duration_s']:.2f}s "
            f"events={len(near['events_over_threshold'])}; "
            f"raw max={raw['max_duration_s']:.2f}s "
            f"events={len(raw['events_over_threshold'])} "
            f"moving_repeats={raw['arm_moving_repeat_intervals']}; "
            f"raw_status={camera_summary['raw_status_counts']}"
        )
        print(f"       verdict: {camera_summary['verdict']}")
    print(f"CSV  : {csv_path}")
    print(f"JSON : {json_path}")
    if snapshot_dir.exists():
        print(f"PNG  : {snapshot_dir}")
    print("=" * 78)

    return 0 if stop_reason in ("duration_complete", "keyboard_interrupt") else 1


if __name__ == "__main__":
    raise SystemExit(main())
