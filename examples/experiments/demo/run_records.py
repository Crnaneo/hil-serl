"""Durable replay chunks and evaluation records; no JAX or robot imports."""

import json
import os
import pickle
from pathlib import Path
import tempfile
import time
import uuid

from experiments.demo.episode_metadata import END_INFO_KEYS


class ReplayChunkWriter:
    """Publish complete pickle files without overwriting earlier chunks.

    Each successfully published stream is cleared independently, so retrying
    after a failure writing the other stream cannot duplicate its rows.
    """

    def __init__(self, checkpoint_path):
        self.root = Path(checkpoint_path) if checkpoint_path else None
        self.last = {}

    def flush(self, step, online, takeover):
        if self.root is None:
            return {}
        saved = {}
        for name, rows in (("buffer", online), ("demo_buffer", takeover)):
            if not rows:
                continue
            directory = self.root / name
            directory.mkdir(parents=True, exist_ok=True)
            index = max(int(step), self.last.get(name, -1) + 1)
            while (directory / f"transitions_{index}.pkl").exists():
                index += 1
            target = directory / f"transitions_{index}.pkl"
            fd, temporary = tempfile.mkstemp(prefix=".transitions_", suffix=".tmp", dir=directory)
            try:
                with os.fdopen(fd, "wb") as stream:
                    pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
                    stream.flush()
                    os.fsync(stream.fileno())
                # link is atomic and refuses to replace an existing target.
                os.link(temporary, target)
                saved[name] = len(rows)
                rows.clear()
                self.last[name] = index
            finally:
                Path(temporary).unlink(missing_ok=True)
        return saved


def _json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


class EpisodeJournal:
    def __init__(self, directory, metadata):
        self.run_id = uuid.uuid4().hex
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"episodes_{time.time_ns()}_{self.run_id[:8]}.jsonl"
        self.file = self.path.open("x", encoding="utf-8")
        self.write("run", **metadata)

    def write(self, kind, **record):
        row = {**record, "record_type": kind, "run_id": self.run_id, "wall_time": time.time()}
        self.file.write(json.dumps(row, default=_json_value, allow_nan=False) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    def episode(self, info, **record):
        self.write("episode", **{k: info[k] for k in END_INFO_KEYS if k in info},
                   **record, bootstrap_mask=info.get("bootstrap_mask"),
                   final_policy_version=info.get("policy_version"),
                   final_command_id=info.get("command_id"))

    def close(self):
        self.file.close()


def load_evaluation_plan(path, count):
    if not path:
        if count <= 0:
            raise ValueError("Evaluation requires --eval_n_trajs > 0 or an --eval_plan")
        return [{"trial_id": f"trial-{i + 1}", "layout_id": "uncontrolled", "placement": ""}
                for i in range(count)]
    plan = json.loads(Path(path).read_text())
    trials = plan.get("trials", [])
    if not trials:
        raise ValueError("Evaluation plan must contain a nonempty trials list")
    seen = set()
    for trial in trials:
        for key in ("trial_id", "layout_id", "placement"):
            if not isinstance(trial.get(key), str) or not trial[key].strip():
                raise ValueError(f"Every trial needs a nonempty {key}")
        if trial["trial_id"] in seen:
            raise ValueError("Evaluation trial_id values must be unique")
        seen.add(trial["trial_id"])
    if count and count != len(trials):
        raise ValueError("eval_n_trajs must match the plan length, or be zero")
    return [{key: trial[key] for key in ("trial_id", "layout_id", "placement")} for trial in trials]
