"""Episode semantics and provenance, without model or robot dependencies."""

import hashlib
from pathlib import Path

MASK_SEMANTICS_VERSION = "droid_failure_stop_v1"
END_INFO_KEYS = (
    "mark", "operator_stop", "succeed", "termination_reason", "local_horizon_reached",
    "terminated", "truncated", "episode_end", "episode_step", "max_episode_length",
    "mask_semantics_version", "actor_episode_id", "classifier_version",
)


def checkpoint_fingerprint(path):
    """Fingerprint the selected checkpoint, including directory checkpoints."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"Empty checkpoint: {root}")
    for file in files:
        digest.update((file.name if root.is_file() else file.relative_to(root).as_posix()).encode())
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return f"{root.name}:sha256:{digest.hexdigest()}"
