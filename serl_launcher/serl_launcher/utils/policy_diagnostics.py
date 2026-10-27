"""Per-step policy evidence, separate from replay and camera/robot access."""
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np


def sample_policy_actions(agent, observations, *, seed, deterministic=False, diagnostics=True):
    """Sample once; diagnostics, when supported, describe that exact forward."""
    import jax
    observations = jax.device_put(observations)
    if diagnostics and hasattr(agent, "sample_actions_with_diagnostics"):
        actions, distribution = agent.sample_actions_with_diagnostics(
            observations, seed=seed, argmax=deterministic
        )
        actions, distribution = jax.device_get((actions, distribution))
        return np.asarray(actions), distribution
    actions = agent.sample_actions(observations, seed=seed, argmax=deterministic)
    return np.asarray(jax.device_get(actions)), None


class ActionDiagnostics:
    """Line-flushed JSONL. Model versions are local receive IDs, not learner steps.

    Executed actions have replay semantics: HIL may be reconstructed measured
    motion, whereas autonomous actions are adapted commands, not measured motion.
    Deltas reset at episode, invalid-transition and control-source boundaries.
    """

    def __init__(self, directory="timing_logs"):
        self.previous = None
        self.episode = 0
        self.file = None
        self.path = Path(directory) / f"actor_actions_{time.time_ns()}_{os.getpid()}.jsonl"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.file = self.path.open("x", buffering=1, encoding="utf-8")
        except OSError as exc:
            warnings.warn(f"Action diagnostics disabled: {exc}")

    def write(self, *, step, policy_version, distribution, sampled_action,
              submitted_action, executed_action, wire_action=None, intervened=False,
              valid=True, done=False, source="policy", context=None):
        if self.file is None:
            return {}

        def vector(value):
            return None if value is None else np.asarray(value, dtype=float).reshape(-1).tolist()

        row = dict(
            wall_time=time.time(), step=int(step), episode=self.episode,
            policy_version=policy_version, source=source, intervened=bool(intervened),
            transition_valid=bool(valid), done=bool(done),
            mu=vector(distribution["mu"]) if distribution else None,
            sigma=vector(distribution["sigma"]) if distribution else None,
            mode=vector(distribution["mode"]) if distribution else None,
            sampled_action=vector(sampled_action), submitted_action=vector(submitted_action),
            executed_action=vector(executed_action) if valid else None,
            wire_action=vector(wire_action),
            grasp_q_values=vector(distribution.get("grasp_q_values")) if distribution else None,
        )
        context = context or {}
        for key in ("episode_id", "actor_episode_id", "command_id", "request_id", "control_step",
                    "episode_step", "max_episode_length", "termination_reason", "bootstrap_mask",
                    "mask_semantics_version", "classifier_version", "gripper_commanded_target",
                    "gripper_measured_position", "grasp_penalty"):
            value = context.get(key)
            row[key] = value.item() if isinstance(value, np.generic) else value
        prev = self.previous
        comparable = (prev is not None and valid and prev["transition_valid"]
                      and not prev["done"] and prev["intervened"] == bool(intervened)
                      and prev["source"] == source)
        row["policy_version_changed"] = (
            prev["policy_version"] != policy_version if comparable else None
        )
        stats = {}
        if row["grasp_q_values"] is not None:
            q = np.asarray(row["grasp_q_values"])
            if q.shape == (3,):
                for name, value in zip(("close", "hold", "open"), q):
                    stats[f"grasp_q_{name}"] = float(value)
                row["grasp_q_argmax_action"] = int(q.argmax()) - 1
                row["grasp_q_top_gap"] = float(np.sort(q)[-1] - np.sort(q)[-2])
                stats["grasp_q_top_gap"] = row["grasp_q_top_gap"]
        for name in ["mu", "sigma", "mode", "sampled_action", "executed_action"]:
            if row[name] is not None:
                for axis, value in zip(["x", "y", "z", "rx", "ry", "rz"], row[name][:6]):
                    stats[f"{name}_{axis}"] = value
        if row["policy_version_changed"] is not None:
            stats["policy_version_changed"] = float(row["policy_version_changed"])
        for name in ["sampled_action", "mode", "executed_action"]:
            delta = None
            if comparable and row[name] is not None and prev[name] is not None:
                delta = (np.asarray(row[name])[:6] - np.asarray(prev[name])[:6]).tolist()
                stats[f"{name}_delta_abs_mean"] = float(np.abs(delta).mean())
                stats[f"{name}_delta_abs_max"] = float(np.abs(delta).max())
            row[f"{name}_delta"] = delta
        if row["sigma"] is not None:
            stats["sigma_mean"] = float(np.mean(row["sigma"]))
            stats["sigma_max"] = float(np.max(row["sigma"]))
        if row["mode"] is not None:
            stats["sample_to_mode_abs_mean"] = float(np.abs(
                np.asarray(row["sampled_action"])[:6] - row["mode"]
            ).mean())
        try:
            self.file.write(json.dumps(row, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            warnings.warn(f"Action diagnostics disabled after write failure: {exc}")
            self.close()
            return {}
        self.previous = row if valid and not done else None
        if done:
            self.episode += 1
        return stats

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass
            self.file = None
