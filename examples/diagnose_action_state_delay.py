#!/usr/bin/env python3
"""Directly measure action-to-state latency on the robot WebSocket servers.

This diagnostic uses the same wire protocol as the demo environment:

* ``ws://HOST:8000`` receives msgpack ``{"action": [7 floats]}`` and returns
  an acknowledgement.
* ``ws://HOST:8765`` receives text ``"get"`` and returns a JSON state.

The action connection sends a small alternating joint delta every 100 ms while
an independent state connection requests a state every 10 ms.  Alternating the
sign keeps the arm near its starting pose and makes a one-cycle delay visible:
after every command the measured joint velocity should reverse direction.

The script saves raw timing/state summaries as CSV plus an automatically
generated JSON report.  It does not decode images, but the full state payload
is still transferred, matching the formal task's communication path.

Safety:
  * Stop the formal actor and ws_bridge before running this script.
  * The default delta is only 0.02 rad on one arm joint and the gripper command
    is always 0 (hold).
  * Motion is disabled unless ``--execute`` is supplied.
  * Ctrl+C stops the test and a final zero-delta command is sent best-effort.

Example:

  conda run -n hilserl python examples/diagnose_action_state_delay.py \
      --execute --duration 20
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client


DEFAULT_HOST = "192.168.24.101"
DEFAULT_ACTION_PORT = 8000
DEFAULT_STATE_PORT = 8765

# Same joint workspace used by examples/experiments/demo/config.py.  This is a
# diagnostic guard, not a replacement for the robot's own safety limits.
JOINT_LOW = np.array([-0.85, -2.05, -0.2, -0.8, -1.9, -0.8])
JOINT_HIGH = np.array([0.85, 3.14, 1.8, 0.8, 2.35, 0.8])


def _connect(url: str, timeout: float):
    kwargs = dict(
        compression=None,
        max_size=None,
        open_timeout=timeout,
        close_timeout=timeout,
    )
    try:
        return websockets.sync.client.connect(url, proxy=None, **kwargs)
    except TypeError:
        # websockets versions before proxy= was added.
        return websockets.sync.client.connect(url, **kwargs)


def _close(ws) -> None:
    if ws is None:
        return
    try:
        ws.close()
    except Exception:
        pass


def _as_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _array(value: Any, length: int, fill: float = float("nan")) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        result = np.empty(0, dtype=np.float64)
    out = np.full(length, fill, dtype=np.float64)
    copy_n = min(length, result.size)
    if copy_n:
        out[:copy_n] = result[:copy_n]
    return out


def _request_state(ws, timeout: float) -> dict[str, Any]:
    request_start = time.perf_counter()
    ws.send("get")
    request_sent = time.perf_counter()
    raw = ws.recv(timeout=timeout)
    response_received = time.perf_counter()
    if not isinstance(raw, str):
        raise ValueError("state server returned binary data; expected JSON text")
    data = json.loads(raw)
    parsed = time.perf_counter()
    if not isinstance(data, dict) or not isinstance(data.get("state"), dict):
        raise ValueError("state response has no object at data['state']")
    return {
        "data": data,
        "request_start_abs": request_start,
        "request_sent_abs": request_sent,
        "recv_abs": response_received,
        "parsed_abs": parsed,
        "response_bytes": len(raw.encode("utf-8")),
    }


def _state_record(result: dict[str, Any], start_abs: float, sample_idx: int) -> dict[str, Any]:
    data = result["data"]
    state = data["state"]
    q = _array(state.get("joint_positions"), 7)
    velocity = _array(state.get("joint_vel"), 7)
    joint_delta = _array(state.get("joint_delta"), 7)
    command = data.get("last_joint_command")
    command = command if isinstance(command, dict) else {}
    command_positions = _array(command.get("positions"), 6)
    command_delta = _array(command.get("delta_from_state"), 6)
    return {
        "sample_idx": sample_idx,
        "request_start_s": result["request_start_abs"] - start_abs,
        "request_sent_s": result["request_sent_abs"] - start_abs,
        "recv_s": result["recv_abs"] - start_abs,
        "parsed_s": result["parsed_abs"] - start_abs,
        "rtt_ms": (result["recv_abs"] - result["request_start_abs"]) * 1000.0,
        "parse_ms": (result["parsed_abs"] - result["recv_abs"]) * 1000.0,
        "response_bytes": result["response_bytes"],
        "robot_state_timestamp": _as_float(state.get("timestamp")),
        "joint_state_timestamp": _as_float(
            ((data.get("joints") or {}).get("wx250s") or {}).get("timestamp")
        ),
        "follow_mode": _as_float(data.get("follow_mode")),
        "mark": _as_float(data.get("mark")),
        "reward": _as_float(data.get("reward")),
        "q": q,
        "joint_vel": velocity,
        "joint_delta": joint_delta,
        "command_timestamp": _as_float(command.get("timestamp")),
        "command_positions": command_positions,
        "command_delta": command_delta,
    }


def _decode_ack(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        text = raw.strip()
        return {
            "accepted": text.lower() in {"success", "ok", "accepted", "true"},
            "summary": text[:200],
            "request_seq": float("nan"),
            "request_recv_time": float("nan"),
        }
    if not isinstance(raw, (bytes, bytearray)):
        return {
            "accepted": False,
            "summary": repr(raw)[:200],
            "request_seq": float("nan"),
            "request_recv_time": float("nan"),
        }
    try:
        decoded = msgpack.unpackb(raw, raw=False)
    except Exception:
        return {
            "accepted": True,
            "summary": f"binary:{len(raw)}B",
            "request_seq": float("nan"),
            "request_recv_time": float("nan"),
        }
    if not isinstance(decoded, dict):
        return {
            "accepted": True,
            "summary": repr(decoded)[:200],
            "request_seq": float("nan"),
            "request_recv_time": float("nan"),
        }
    meta = decoded.get("request_action_meta") or {}
    if not isinstance(meta, dict):
        meta = {}
    error = decoded.get("error")
    return {
        "accepted": error is None,
        "summary": "structured_ack" if error is None else f"error:{error}",
        "request_seq": _as_float(meta.get("seq")),
        "request_recv_time": _as_float(meta.get("recv_time")),
    }


def _sleep_until(deadline: float, stop: threading.Event) -> bool:
    while not stop.is_set():
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return True
        stop.wait(min(remaining, 0.05))
    return False


def _percentile(values: list[float], percent: float) -> float:
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return float("nan")
    position = (len(clean) - 1) * percent / 100.0
    low = int(math.floor(position))
    high = min(low + 1, len(clean) - 1)
    fraction = position - low
    return clean[low] + fraction * (clean[high] - clean[low])


def _stats_ms(values: list[float]) -> dict[str, float | int]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"),
                "p90": float("nan"), "p95": float("nan"), "p99": float("nan"),
                "max": float("nan")}
    return {
        "n": len(clean),
        "mean": statistics.fmean(clean),
        "p50": _percentile(clean, 50),
        "p90": _percentile(clean, 90),
        "p95": _percentile(clean, 95),
        "p99": _percentile(clean, 99),
        "max": max(clean),
    }


def _first_sustained_index(flags: list[bool], required: int) -> int | None:
    run = 0
    for idx, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= required:
            return idx - required + 1
    return None


def _analyze(
    states: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    joint: int,
    amplitude: float,
    action_period: float,
    poll_period: float,
    motion_velocity: float,
    confirm_samples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    states = sorted(states, key=lambda row: row["recv_s"])
    actions = sorted(
        [row for row in actions if row.get("kind") == "pulse"],
        key=lambda row: row["send_start_s"],
    )
    receive_times = [row["recv_s"] for row in states]
    request_times = [row["request_start_s"] for row in states]

    # Polling at 100Hz is faster than the robot's joint-state publisher.  Build
    # a second sequence containing only fresh robot samples; otherwise repeated
    # cached poses insert zero velocities and defeat sustained-motion detection.
    fresh_states: list[dict[str, Any]] = []
    for row in states:
        row["estimated_velocity"] = np.full(7, np.nan)
        state_ts = row["joint_state_timestamp"]
        if fresh_states:
            previous_ts = fresh_states[-1]["joint_state_timestamp"]
            same_timestamp = (
                math.isfinite(state_ts)
                and math.isfinite(previous_ts)
                and abs(state_ts - previous_ts) <= 1e-9
            )
            if same_timestamp:
                continue
        if not fresh_states:
            fresh_states.append(row)
            continue
        previous = fresh_states[-1]
        if math.isfinite(state_ts) and math.isfinite(previous["joint_state_timestamp"]):
            dt = state_ts - previous["joint_state_timestamp"]
        else:
            dt = row["recv_s"] - previous["recv_s"]
        if dt > 1e-6:
            row["estimated_velocity"] = (row["q"] - previous["q"]) / dt
        fresh_states.append(row)
    fresh_receive_times = [row["recv_s"] for row in fresh_states]
    fresh_request_times = [row["request_start_s"] for row in fresh_states]

    def effective_velocity(state: dict[str, Any]) -> float:
        measured = float(state["joint_vel"][joint])
        if math.isfinite(measured):
            return measured
        return float(state["estimated_velocity"][joint])

    event_rows: list[dict[str, Any]] = []
    command_delays: list[float] = []
    command_request_delays: list[float] = []
    motion_delays: list[float] = []
    motion_request_delays: list[float] = []
    poll_ms = int(round(poll_period * 1000))
    # The sample at exactly 100ms may already contain the following command,
    # so only evaluate waits strictly inside the current action interval.
    waits_ms = list(range(poll_ms, int(round(action_period * 1000)), poll_ms))
    wait_progress: dict[int, list[float]] = {delay: [] for delay in waits_ms}
    wait_velocity_match: dict[int, list[bool]] = {delay: [] for delay in waits_ms}

    for action_idx, action in enumerate(actions):
        send_s = action["send_start_s"]
        next_send_s = (
            actions[action_idx + 1]["send_start_s"]
            if action_idx + 1 < len(actions)
            else send_s + action_period
        )
        before_idx = bisect.bisect_right(receive_times, send_s) - 1
        if before_idx < 0:
            continue
        baseline = states[before_idx]
        baseline_q = float(baseline["q"][joint])
        baseline_command_ts = baseline["command_timestamp"]
        action_component = float(action["action"][joint])
        if abs(action_component) < 1e-12:
            continue
        sign = 1 if action_component > 0 else -1

        window_start = bisect.bisect_left(receive_times, send_s)
        window_end = bisect.bisect_left(receive_times, next_send_s)
        window = states[window_start:window_end]

        command_delay_ms = float("nan")
        command_request_delay_ms = float("nan")
        for state in window:
            command_ts = state["command_timestamp"]
            changed = math.isfinite(command_ts) and (
                not math.isfinite(baseline_command_ts)
                or abs(command_ts - baseline_command_ts) > 1e-9
            )
            if changed:
                command_delay_ms = (state["recv_s"] - send_s) * 1000.0
                command_request_delay_ms = (state["request_start_s"] - send_s) * 1000.0
                command_delays.append(command_delay_ms)
                command_request_delays.append(command_request_delay_ms)
                break

        fresh_window_start = bisect.bisect_left(fresh_receive_times, send_s)
        fresh_window_end = bisect.bisect_left(fresh_receive_times, next_send_s)
        fresh_window = fresh_states[fresh_window_start:fresh_window_end]
        direction_flags = [
            bool(
                math.isfinite(effective_velocity(state))
                and sign * effective_velocity(state) >= motion_velocity
            )
            for state in fresh_window
        ]
        onset_idx = _first_sustained_index(direction_flags, confirm_samples)
        motion_delay_ms = float("nan")
        motion_request_delay_ms = float("nan")
        if onset_idx is not None:
            motion_delay_ms = (fresh_window[onset_idx]["recv_s"] - send_s) * 1000.0
            motion_request_delay_ms = (
                fresh_window[onset_idx]["request_start_s"] - send_s
            ) * 1000.0
            motion_delays.append(motion_delay_ms)
            motion_request_delays.append(motion_request_delay_ms)

        fraction_delays: dict[int, float] = {}
        for fraction in (10, 50, 90):
            threshold = amplitude * fraction / 100.0
            value = float("nan")
            for state in window:
                progress_rad = sign * (float(state["q"][joint]) - baseline_q)
                if progress_rad >= threshold:
                    value = (state["recv_s"] - send_s) * 1000.0
                    break
            fraction_delays[fraction] = value

        for delay_ms in waits_ms:
            target_s = send_s + delay_ms / 1000.0
            # Match formal env semantics: ACTION_SETTLE_DELAY controls when the
            # state request starts, then the state RTT is paid on top.
            state_idx = bisect.bisect_left(request_times, target_s)
            if state_idx >= len(states):
                continue
            state = states[state_idx]
            # Do not silently attribute a sample from after the following
            # command to this action.
            if state["recv_s"] >= next_send_s:
                continue
            progress = sign * (float(state["q"][joint]) - baseline_q) / amplitude
            wait_progress[delay_ms].append(progress)
            # Direction is evaluated on the first genuinely new robot joint
            # sample requested after the candidate wait, not a cached 100Hz
            # response carrying a repeated pose.
            fresh_idx = bisect.bisect_left(fresh_request_times, target_s)
            if fresh_idx < len(fresh_states):
                fresh_state = fresh_states[fresh_idx]
                if fresh_state["recv_s"] < next_send_s:
                    velocity = effective_velocity(fresh_state)
                    wait_velocity_match[delay_ms].append(
                        math.isfinite(velocity) and sign * velocity >= motion_velocity
                    )

        event_rows.append(
            {
                "action_idx": action["action_idx"],
                "sign": sign,
                "scheduled_s": action["scheduled_s"],
                "send_start_s": send_s,
                "send_late_ms": action["send_late_ms"],
                "ack_ms": action["ack_ms"],
                "accepted": action["accepted"],
                "baseline_q": baseline_q,
                "command_visible_request_delay_ms": command_request_delay_ms,
                "command_visible_delay_ms": command_delay_ms,
                "expected_motion_request_delay_ms": motion_request_delay_ms,
                "expected_motion_delay_ms": motion_delay_ms,
                "progress_10_delay_ms": fraction_delays[10],
                "progress_50_delay_ms": fraction_delays[50],
                "progress_90_delay_ms": fraction_delays[90],
            }
        )

    wait_table: list[dict[str, Any]] = []
    onset_wait_ms = None
    half_effect_wait_ms = None
    near_complete_wait_ms = None
    for delay_ms in waits_ms:
        progress = wait_progress[delay_ms]
        matches = wait_velocity_match[delay_ms]
        positive_fraction = (
            sum(value >= 0.05 for value in progress) / len(progress) if progress else float("nan")
        )
        velocity_match_fraction = sum(matches) / len(matches) if matches else float("nan")
        row = {
            "wait_ms": delay_ms,
            "samples": len(progress),
            "direction_samples": len(matches),
            "positive_progress_fraction": positive_fraction,
            "expected_velocity_fraction": velocity_match_fraction,
            "progress_p10": _percentile(progress, 10),
            "progress_p50": _percentile(progress, 50),
            "progress_p90": _percentile(progress, 90),
        }
        wait_table.append(row)
        enough_samples = len(progress) >= max(5, len(event_rows) // 2)
        if enough_samples:
            if (
                onset_wait_ms is None
                and len(matches) >= max(5, len(event_rows) // 2)
                and velocity_match_fraction >= 0.90
            ):
                onset_wait_ms = delay_ms
            # p10 >= threshold means at least 90% of evaluated actions have
            # reached that fraction of the requested joint delta.
            if half_effect_wait_ms is None and row["progress_p10"] >= 0.50:
                half_effect_wait_ms = delay_ms
            if near_complete_wait_ms is None and row["progress_p10"] >= 0.90:
                near_complete_wait_ms = delay_ms

    state_intervals_ms = [
        (states[idx]["recv_s"] - states[idx - 1]["recv_s"]) * 1000.0
        for idx in range(1, len(states))
    ]
    action_intervals_ms = [
        (actions[idx]["send_start_s"] - actions[idx - 1]["send_start_s"]) * 1000.0
        for idx in range(1, len(actions))
    ]
    joint_timestamp_updates_ms: list[float] = []
    joint_timestamp_duplicates = 0
    q_duplicates = 0
    last_joint_update_recv_s = None
    for idx in range(1, len(states)):
        previous = states[idx - 1]
        current = states[idx]
        previous_ts = previous["joint_state_timestamp"]
        current_ts = current["joint_state_timestamp"]
        if (
            math.isfinite(previous_ts)
            and math.isfinite(current_ts)
            and abs(current_ts - previous_ts) <= 1e-9
        ):
            joint_timestamp_duplicates += 1
        elif math.isfinite(current_ts):
            if last_joint_update_recv_s is not None:
                joint_timestamp_updates_ms.append(
                    (current["recv_s"] - last_joint_update_recv_s) * 1000.0
                )
            last_joint_update_recv_s = current["recv_s"]
        if np.array_equal(previous["q"], current["q"], equal_nan=True):
            q_duplicates += 1
    transition_count = max(len(states) - 1, 0)
    summary = {
        "joint": joint,
        "observed_joint_span_rad": (
            float(np.ptp([row["q"][joint] for row in states])) if states else float("nan")
        ),
        "initial_to_final_joint_delta_rad": (
            float(states[-1]["q"][joint] - states[0]["q"][joint])
            if states else float("nan")
        ),
        "state_samples": len(states),
        "action_samples": len(actions),
        "accepted_actions": sum(bool(row["accepted"]) for row in actions),
        "state_interval_ms": _stats_ms(state_intervals_ms),
        "state_rtt_ms": _stats_ms([row["rtt_ms"] for row in states]),
        "joint_state_update_interval_ms": _stats_ms(joint_timestamp_updates_ms),
        "joint_state_timestamp_duplicate_fraction": (
            joint_timestamp_duplicates / transition_count
            if transition_count else float("nan")
        ),
        "joint_pose_exact_duplicate_fraction": (
            q_duplicates / transition_count if transition_count else float("nan")
        ),
        "action_interval_ms": _stats_ms(action_intervals_ms),
        "action_ack_ms": _stats_ms([row["ack_ms"] for row in actions]),
        "command_visible_request_delay_ms": _stats_ms(command_request_delays),
        "command_visible_delay_ms": _stats_ms(command_delays),
        "expected_motion_request_delay_ms": _stats_ms(motion_request_delays),
        "expected_motion_delay_ms": _stats_ms(motion_delays),
        "motion_onset_wait_ms": onset_wait_ms,
        "half_effect_wait_ms": half_effect_wait_ms,
        "near_complete_wait_ms": near_complete_wait_ms,
        # A transition intended to represent the full joint-delta action should
        # use the conservative near-complete criterion.  None is an important
        # result: no fixed wait inside a 100ms cycle made the action complete.
        "recommended_wait_ms": near_complete_wait_ms,
        "recommendation_rule": (
            "earliest post-action state-request delay whose progress p10 is "
            ">=0.90 (at least 90% action progress in at least 90% of events)"
        ),
        "wait_table": wait_table,
    }
    return summary, event_rows


def _write_state_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    scalar_fields = [
        "sample_idx", "request_start_s", "request_sent_s", "recv_s", "parsed_s",
        "rtt_ms", "parse_ms", "response_bytes", "robot_state_timestamp",
        "joint_state_timestamp", "follow_mode", "mark", "reward", "command_timestamp",
    ]
    # Keep scalar_fields unchanged: it is also used to copy scalar values from
    # each row below.  ``fields = scalar_fields`` would alias and extend both
    # lists with q0/... names that don't exist as top-level row keys.
    fields = list(scalar_fields)
    fields += [f"q{idx}" for idx in range(7)]
    fields += [f"joint_vel{idx}" for idx in range(7)]
    fields += [f"estimated_vel{idx}" for idx in range(7)]
    fields += [f"joint_delta{idx}" for idx in range(7)]
    fields += [f"command_position{idx}" for idx in range(6)]
    fields += [f"command_delta{idx}" for idx in range(6)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {field: row[field] for field in scalar_fields}
            for idx in range(7):
                out[f"q{idx}"] = row["q"][idx]
                out[f"joint_vel{idx}"] = row["joint_vel"][idx]
                out[f"estimated_vel{idx}"] = row.get(
                    "estimated_velocity", np.full(7, np.nan)
                )[idx]
                out[f"joint_delta{idx}"] = row["joint_delta"][idx]
            for idx in range(6):
                out[f"command_position{idx}"] = row["command_positions"][idx]
                out[f"command_delta{idx}"] = row["command_delta"][idx]
            writer.writerow(out)


def _write_action_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "action_idx", "kind", "sign", "scheduled_s", "send_start_s", "send_done_s",
        "ack_done_s", "send_late_ms", "send_ms", "ack_ms", "accepted", "ack_summary",
        "request_seq", "request_recv_time",
    ] + [f"action{idx}" for idx in range(7)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {field: row.get(field) for field in fields if not field.startswith("action")}
            out["action_idx"] = row["action_idx"]
            for idx in range(7):
                out[f"action{idx}"] = row["action"][idx]
            writer.writerow(out)


def _write_event_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0].keys()) if rows else ["action_idx"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _format_ms(value: Any) -> str:
    return "N/A" if value is None or not math.isfinite(float(value)) else f"{float(value):.1f} ms"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Direct 10Hz action / 100Hz state timing diagnostic"
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--action-port", type=int, default=DEFAULT_ACTION_PORT)
    parser.add_argument("--state-port", type=int, default=DEFAULT_STATE_PORT)
    parser.add_argument("--duration", type=float, default=20.0, help="pulse duration in seconds")
    parser.add_argument("--action-interval-ms", type=float, default=100.0)
    parser.add_argument("--state-interval-ms", type=float, default=10.0)
    parser.add_argument("--joint", type=int, default=0, help="single arm joint index, 0..5")
    parser.add_argument(
        "--joints",
        help="comma-separated arm joints to move together, e.g. 0,1,2,4; overrides --joint",
    )
    parser.add_argument("--amplitude", type=float, default=0.02, help="per-joint delta in radians")
    parser.add_argument("--warmup", type=float, default=1.0)
    parser.add_argument("--post-observe", type=float, default=1.0)
    parser.add_argument("--io-timeout", type=float, default=1.0)
    parser.add_argument("--connect-timeout", type=float, default=5.0)
    parser.add_argument("--motion-velocity", type=float, default=0.02, help="rad/s threshold")
    parser.add_argument(
        "--confirm-samples",
        type=int,
        default=1,
        help="fresh joint-state updates required for onset; default 1 at ~40Hz publisher rate",
    )
    parser.add_argument(
        "--max-excursion",
        type=float,
        default=0.08,
        help="abort if any arm joint moves this far from its initial pose (rad)",
    )
    parser.add_argument("--allow-non-policy-mode", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="action_state_delay_logs",
        help="parent output directory",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="required safety acknowledgement: actually move the robot",
    )
    args = parser.parse_args()

    if not args.execute:
        parser.error("motion is disabled; inspect the robot, stop actor/bridge, then add --execute")
    try:
        selected_joints = (
            sorted({int(value.strip()) for value in args.joints.split(",") if value.strip()})
            if args.joints
            else [args.joint]
        )
    except ValueError:
        parser.error("--joints must be comma-separated integers, e.g. 0,1,2,4")
    if not selected_joints or any(joint < 0 or joint >= 6 for joint in selected_joints):
        parser.error("all selected joints must be in 0..5")
    if args.duration <= 0 or args.action_interval_ms <= 0 or args.state_interval_ms <= 0:
        parser.error("duration and intervals must be positive")
    if args.state_interval_ms >= args.action_interval_ms:
        parser.error("--state-interval-ms must be smaller than --action-interval-ms")
    if not 0 < args.amplitude <= 0.1:
        parser.error("--amplitude must be in (0, 0.1] rad")
    if args.io_timeout <= 0 or args.connect_timeout <= 0:
        parser.error("timeouts must be positive")
    if args.confirm_samples < 1:
        parser.error("--confirm-samples must be >= 1")
    if args.max_excursion <= args.amplitude:
        parser.error("--max-excursion must be greater than --amplitude")

    action_period = args.action_interval_ms / 1000.0
    state_period = args.state_interval_ms / 1000.0
    action_count = max(2, int(round(args.duration / action_period)))
    if action_count % 2:
        action_count += 1
    actual_action_duration = action_count * action_period

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir).resolve() / f"action_state_delay_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    state_path = output_dir / "states.csv"
    action_path = output_dir / "actions.csv"
    event_path = output_dir / "events.csv"
    summary_path = output_dir / "summary.json"

    state_url = f"ws://{args.host}:{args.state_port}"
    action_url = f"ws://{args.host}:{args.action_port}"
    print("=" * 78)
    print("hil-serl direct action/state delay diagnostic")
    print(f"state                  : {state_url} every {args.state_interval_ms:.1f} ms")
    print(f"action                 : {action_url} every {args.action_interval_ms:.1f} ms")
    print(
        f"pulse                  : joints {selected_joints}, "
        f"+/-{args.amplitude:.4f} rad each, gripper=0"
    )
    print(f"duration               : {actual_action_duration:.2f}s ({action_count} pulses)")
    print(f"output                 : {output_dir}")
    print("SAFETY                 : stop formal actor/ws_bridge; keep clear of the robot")
    print("=" * 78)

    state_ws = None
    action_ws = None
    stop = threading.Event()
    lock = threading.Lock()
    state_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    start_abs = time.perf_counter()
    state_thread = None
    action_thread = None

    try:
        print(f"[CONNECT] state  -> {state_url}")
        state_ws = _connect(state_url, args.connect_timeout)
        print("[CONNECTED] state")
        initial_result = _request_state(state_ws, args.io_timeout)
        initial = _state_record(initial_result, start_abs, 0)
        q_initial = initial["q"]
        if not np.all(np.isfinite(q_initial[:6])):
            raise RuntimeError(f"invalid initial joint state: {q_initial}")
        follow_mode = initial["follow_mode"]
        print(
            f"[STATE] follow_mode={follow_mode:g}, q={np.round(q_initial[:6], 4).tolist()}, "
            f"RTT={initial['rtt_ms']:.2f} ms, payload={initial['response_bytes']/1024:.1f} KB"
        )
        if (
            not args.allow_non_policy_mode
            and math.isfinite(follow_mode)
            and int(follow_mode) != 1
        ):
            raise RuntimeError(
                f"follow_mode={int(follow_mode)}; expected policy mode 1. "
                "Switch to policy control or use --allow-non-policy-mode deliberately."
            )

        center_directions: dict[int, int] = {}
        for joint in selected_joints:
            low_margin = q_initial[joint] - JOINT_LOW[joint]
            high_margin = JOINT_HIGH[joint] - q_initial[joint]
            if min(low_margin, high_margin) < args.amplitude * 1.5:
                raise RuntimeError(
                    f"joint {joint} is too close to configured workspace boundary: "
                    f"q={q_initial[joint]:.4f}, range="
                    f"[{JOINT_LOW[joint]:.4f}, {JOINT_HIGH[joint]:.4f}]"
                )
            center = (JOINT_LOW[joint] + JOINT_HIGH[joint]) / 2.0
            center_directions[joint] = 1 if q_initial[joint] <= center else -1

        print(f"[CONNECT] action -> {action_url}")
        action_ws = _connect(action_url, args.connect_timeout)
        print("[CONNECTED] action")
        print(f"[WARMUP] collecting state for {args.warmup:.1f}s before first action")

        with lock:
            state_rows.append(initial)

        run_start_abs = time.perf_counter()
        action_start_abs = run_start_abs + args.warmup
        action_end_abs = action_start_abs + actual_action_duration
        state_end_abs = action_end_abs + args.post_observe

        def state_worker() -> None:
            sample_idx = 1
            deadline = run_start_abs + state_period
            try:
                while not stop.is_set() and time.perf_counter() < state_end_abs:
                    if not _sleep_until(deadline, stop):
                        break
                    result = _request_state(state_ws, args.io_timeout)
                    row = _state_record(result, start_abs, sample_idx)
                    with lock:
                        state_rows.append(row)
                    excursion = float(np.nanmax(np.abs(row["q"][:6] - q_initial[:6])))
                    if excursion >= args.max_excursion:
                        raise RuntimeError(
                            f"safety excursion {excursion:.4f}rad reached "
                            f"limit {args.max_excursion:.4f}rad"
                        )
                    sample_idx += 1
                    deadline += state_period
                    now = time.perf_counter()
                    if deadline < now:
                        # Never burst requests to repay missed 10ms slots.
                        missed = math.floor((now - deadline) / state_period) + 1
                        deadline += missed * state_period
            except Exception as exc:
                with lock:
                    errors.append(f"state worker: {type(exc).__name__}: {exc}")
                stop.set()

        def send_one(action_idx: int, kind: str, sign: int, scheduled_abs: float) -> None:
            action = np.zeros(7, dtype=np.float64)
            if kind == "pulse":
                for joint in selected_joints:
                    action[joint] = sign * center_directions[joint] * args.amplitude
            payload = msgpack.packb({"action": action.tolist()}, use_bin_type=True)
            send_start_abs = time.perf_counter()
            action_ws.send(payload)
            send_done_abs = time.perf_counter()
            ack_raw = action_ws.recv(timeout=args.io_timeout)
            ack_done_abs = time.perf_counter()
            ack = _decode_ack(ack_raw)
            row = {
                "action_idx": action_idx,
                "kind": kind,
                "sign": sign,
                "scheduled_s": scheduled_abs - start_abs,
                "send_start_s": send_start_abs - start_abs,
                "send_done_s": send_done_abs - start_abs,
                "ack_done_s": ack_done_abs - start_abs,
                "send_late_ms": max(0.0, send_start_abs - scheduled_abs) * 1000.0,
                "send_ms": (send_done_abs - send_start_abs) * 1000.0,
                "ack_ms": (ack_done_abs - send_done_abs) * 1000.0,
                "accepted": ack["accepted"],
                "ack_summary": ack["summary"],
                "request_seq": ack["request_seq"],
                "request_recv_time": ack["request_recv_time"],
                "action": action,
            }
            with lock:
                action_rows.append(row)
            if not ack["accepted"]:
                raise RuntimeError(f"action {action_idx} rejected: {ack['summary']}")

        def action_worker() -> None:
            deadline = action_start_abs
            try:
                for action_idx in range(action_count):
                    if not _sleep_until(deadline, stop):
                        return
                    sign = 1 if action_idx % 2 == 0 else -1
                    send_one(action_idx, "pulse", sign, deadline)
                    if action_idx % 10 == 9:
                        elapsed = time.perf_counter() - action_start_abs
                        with lock:
                            sample_count = len(state_rows)
                        print(
                            f"[RUN] {action_idx + 1:4d}/{action_count} actions | "
                            f"{sample_count:5d} states | elapsed={elapsed:6.2f}s"
                        )
                    deadline += action_period
                    now = time.perf_counter()
                    if deadline < now:
                        # Do not send a catch-up burst after a slow ACK.
                        print(
                            f"[OVERRUN] action ACK crossed next 100ms slot by "
                            f"{(now - deadline) * 1000:.1f}ms; re-anchoring"
                        )
                        deadline = now
                _sleep_until(deadline, stop)
                if not stop.is_set():
                    send_one(action_count, "stop_zero", 0, deadline)
            except Exception as exc:
                with lock:
                    errors.append(f"action worker: {type(exc).__name__}: {exc}")
                stop.set()

        state_thread = threading.Thread(target=state_worker, name="state-poller", daemon=True)
        action_thread = threading.Thread(target=action_worker, name="action-sender", daemon=True)
        state_thread.start()
        action_thread.start()

        while state_thread.is_alive() or action_thread.is_alive():
            state_thread.join(timeout=0.2)
            action_thread.join(timeout=0.2)
            if stop.is_set():
                break
        stop.set()
        state_thread.join(timeout=args.io_timeout + 0.5)
        action_thread.join(timeout=args.io_timeout + 0.5)

    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C received")
        stop.set()
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        errors.append(f"main: {type(exc).__name__}: {exc}")
        stop.set()
    finally:
        stop.set()
        # The action connection must have only one reader/writer at a time.
        # Join its worker before issuing the best-effort safety command.
        for thread in (action_thread, state_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=args.io_timeout + 0.5)
        # Best-effort zero delta.  Do not retry: without a protocol sequence ID,
        # retrying after an uncertain ACK can duplicate a command.
        if action_ws is not None:
            try:
                zero = np.zeros(7, dtype=np.float64)
                action_ws.send(msgpack.packb({"action": zero.tolist()}, use_bin_type=True))
                action_ws.recv(timeout=min(args.io_timeout, 0.5))
                print("[SAFETY] final zero-delta command acknowledged")
            except Exception as exc:
                print(f"[SAFETY] final zero-delta command uncertain: {exc}")
        _close(action_ws)
        _close(state_ws)

    with lock:
        states_snapshot = list(state_rows)
        actions_snapshot = list(action_rows)

    per_joint: dict[str, Any] = {}
    event_rows: list[dict[str, Any]] = []
    if states_snapshot and actions_snapshot:
        for joint in selected_joints:
            joint_summary, joint_events = _analyze(
                states_snapshot,
                actions_snapshot,
                joint,
                args.amplitude,
                action_period,
                state_period,
                args.motion_velocity,
                args.confirm_samples,
            )
            per_joint[str(joint)] = joint_summary
            for event in joint_events:
                event_rows.append({"joint": joint, **event})
        # Keep the historical top-level summary schema for single-joint tools.
        summary = dict(per_joint[str(selected_joints[0])])
        summary["per_joint"] = per_joint
    else:
        summary = {}

    metadata = {
        "created_at": datetime.now().isoformat(),
        "host": args.host,
        "state_url": state_url,
        "action_url": action_url,
        "joints": selected_joints,
        "amplitude_rad": args.amplitude,
        "action_interval_ms": args.action_interval_ms,
        "state_interval_ms": args.state_interval_ms,
        "max_excursion_rad": args.max_excursion,
        "requested_duration_s": args.duration,
        "actual_pulse_duration_s": actual_action_duration,
        "errors": errors,
    }
    report = {"metadata": metadata, "summary": summary}

    try:
        _write_state_csv(state_path, states_snapshot)
        _write_action_csv(action_path, actions_snapshot)
        _write_event_csv(event_path, event_rows)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(report), handle, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"[ERROR] failed to write diagnostic files: {exc}")
        return 1

    print("=" * 78)
    print("SUMMARY")
    print(f"states/actions         : {len(states_snapshot)} / {len(actions_snapshot)}")
    if summary:
        print(f"state interval p50/p95 : {_format_ms(summary['state_interval_ms']['p50'])} / "
              f"{_format_ms(summary['state_interval_ms']['p95'])}")
        print(f"state RTT p50/p95      : {_format_ms(summary['state_rtt_ms']['p50'])} / "
              f"{_format_ms(summary['state_rtt_ms']['p95'])}")
        print(f"joint update p50/p95   : {_format_ms(summary['joint_state_update_interval_ms']['p50'])} / "
              f"{_format_ms(summary['joint_state_update_interval_ms']['p95'])}")
        print(
            f"state duplicate ratio  : timestamp="
            f"{summary['joint_state_timestamp_duplicate_fraction'] * 100:.1f}% / "
            f"pose={summary['joint_pose_exact_duplicate_fraction'] * 100:.1f}%"
        )
        print(f"action ACK p50/p95     : {_format_ms(summary['action_ack_ms']['p50'])} / "
              f"{_format_ms(summary['action_ack_ms']['p95'])}")
        print(f"command request p50/p95: {_format_ms(summary['command_visible_request_delay_ms']['p50'])} / "
              f"{_format_ms(summary['command_visible_request_delay_ms']['p95'])}")
        print(f"command receive p50/p95: {_format_ms(summary['command_visible_delay_ms']['p50'])} / "
              f"{_format_ms(summary['command_visible_delay_ms']['p95'])}")
        print(f"motion request p50/p95 : {_format_ms(summary['expected_motion_request_delay_ms']['p50'])} / "
              f"{_format_ms(summary['expected_motion_request_delay_ms']['p95'])}")
        print(f"motion receive p50/p95 : {_format_ms(summary['expected_motion_delay_ms']['p50'])} / "
              f"{_format_ms(summary['expected_motion_delay_ms']['p95'])}")
        if len(selected_joints) > 1:
            print("per-joint             : joint | span | motion req p50/p95 | onset/50%/90%")
            for joint in selected_joints:
                joint_summary = summary["per_joint"][str(joint)]
                motion = joint_summary["expected_motion_request_delay_ms"]
                wait_values = (
                    joint_summary.get("motion_onset_wait_ms"),
                    joint_summary.get("half_effect_wait_ms"),
                    joint_summary.get("near_complete_wait_ms"),
                )
                waits_text = "/".join(
                    "N/A" if value is None else str(value)
                    for value in wait_values
                )
                print(
                    f"                         j{joint} | "
                    f"{joint_summary['observed_joint_span_rad']:.4f}rad | "
                    f"{_format_ms(motion['p50'])}/{_format_ms(motion['p95'])} | "
                    f"{waits_text}ms"
                )
        onset = summary.get("motion_onset_wait_ms")
        half_effect = summary.get("half_effect_wait_ms")
        near_complete = summary.get("near_complete_wait_ms")
        print(
            f"motion-onset wait      : "
            f"{'NOT FOUND' if onset is None else f'{onset} ms'}"
        )
        print(
            f">=50% effect wait      : "
            f"{'NOT FOUND' if half_effect is None else f'{half_effect} ms'}"
        )
        print(
            f">=90% effect wait      : "
            f"{'NOT FOUND' if near_complete is None else f'{near_complete} ms'}"
        )
        recommendation = summary.get("recommended_wait_ms")
        if recommendation is None:
            print(
                "recommended wait       : NOT FOUND; current action does not "
                f"reliably reach 90% inside one {args.action_interval_ms:.0f}ms period"
            )
        else:
            print(
                f"recommended wait       : {recommendation} ms "
                "(conservative >=90% effect criterion)"
            )
        print("wait table             : wait | positive | direction | progress p10/p50/p90")
        for row in summary["wait_table"]:
            positive = row["positive_progress_fraction"]
            direction = row["expected_velocity_fraction"]
            progress = (row["progress_p10"], row["progress_p50"], row["progress_p90"])
            positive_text = "N/A" if not math.isfinite(positive) else f"{positive * 100:5.1f}%"
            direction_text = "N/A" if not math.isfinite(direction) else f"{direction * 100:5.1f}%"
            progress_text = "/".join(
                "N/A" if not math.isfinite(value) else f"{value:+.2f}"
                for value in progress
            )
            print(
                f"                         {row['wait_ms']:3d}ms | {positive_text} | "
                f"{direction_text} | {progress_text}"
            )
    if errors:
        print(f"status                 : INCOMPLETE ({'; '.join(errors)})")
    else:
        print("status                 : COMPLETE")
    print(f"states CSV             : {state_path}")
    print(f"actions CSV            : {action_path}")
    print(f"events CSV             : {event_path}")
    print(f"summary JSON           : {summary_path}")
    print("=" * 78)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
