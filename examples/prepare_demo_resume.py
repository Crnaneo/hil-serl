"""Remove numbered demos and prepare a lossless top-up using record_demos.py."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle

import numpy as np


def split_episodes(rows):
    episodes, current = [], []
    for row in rows:
        current.append(row)
        if bool(row["dones"]):
            episodes.append(current)
            current = []
    if current:
        raise ValueError("Dataset ends with an incomplete episode")
    if not episodes:
        raise ValueError("Dataset has no complete episodes")
    return episodes


def content_digest(rows):
    """Hash values, including every image/action byte, independent of aliases."""
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, np.ndarray):
            digest.update(b"array" + value.dtype.str.encode() + repr(value.shape).encode())
            if value.dtype.hasobject:
                visit(value.tolist())
            else:
                digest.update(value.tobytes(order="C"))
        elif isinstance(value, dict):
            digest.update(b"dict" + str(len(value)).encode())
            for key in sorted(value, key=str):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(type(value).__name__.encode() + str(len(value)).encode())
            for item in value:
                visit(item)
        else:
            if isinstance(value, np.generic):
                value = value.item()
            blob = pickle.dumps(value, protocol=4)
            digest.update(str(len(blob)).encode() + b":" + blob)

    visit(rows)
    return digest.hexdigest()


def save_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def seed_cache(path, rows, exp_name):
    save_pickle(path, dict(exp_name=exp_name, success_count=len(split_episodes(rows)),
                           transitions=rows, updated_at=datetime.datetime.now().isoformat()))


def prepare(source, drop, exp_name, additional, expected_count=None):
    source = Path(source).resolve()
    rows = pickle.loads(source.read_bytes())
    episodes = split_episodes(rows)
    if expected_count is not None and len(episodes) != expected_count:
        raise ValueError(f"Expected {expected_count} episodes, found {len(episodes)}")
    drop = set(drop)
    if not drop or not drop <= set(range(1, len(episodes) + 1)):
        raise ValueError("Episode numbers must be unique valid 1-based indices")
    if additional <= 0:
        raise ValueError("additional must be positive")
    kept = [i for i in range(1, len(episodes) + 1) if i not in drop]
    retained = [row for i in kept for row in episodes[i - 1]]
    split_episodes(retained)
    folder = source.parent
    if folder.name != "demo_data":
        raise ValueError("Source must be in demo_data, matching the recorder's output directory")
    base = folder / source.name.replace(f"_{len(episodes)}_demos_", f"_{len(kept)}_demos_")
    if base == source:
        base = folder / (source.stem + f"_retained_{len(kept)}.pkl")
    cache = folder / f"{exp_name}_resume_cache.cache"
    plan_path = folder / f"{exp_name}_top_up.json"
    backup = folder / "backups" / (source.name + ".bak")
    for path in (base, cache, plan_path, backup):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    save_pickle(base, retained)
    restored = pickle.loads(base.read_bytes())
    assert content_digest(restored) == content_digest(retained)
    seed_cache(cache, retained, exp_name)
    plan = dict(exp_name=exp_name, base_path=str(base), base_count=len(kept),
                base_transitions=len(retained), base_digest=content_digest(retained),
                target_count=len(kept) + additional, additional=additional,
                removed_original_episodes=sorted(drop), kept_original_episodes=kept,
                original_backup=str(backup), cache_path=str(cache))
    # Move the unfiltered batch outside *.pkl so training cannot load it again.
    backup.parent.mkdir(exist_ok=True)
    os.replace(source, backup)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Kept {len(kept)} episodes / {len(retained)} transitions: {base}")
    print(f"Removed original episodes {sorted(drop)}; original backup: {backup}")
    print(f"Resume cache seeded at {len(kept)}/{plan['target_count']}: {cache}")
    print(f"Plan: {plan_path}")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--drop-episodes", type=int, nargs="+", required=True)
    parser.add_argument("--exp-name", default="demo")
    parser.add_argument("--additional", type=int, default=2)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    prepare(args.source, args.drop_episodes, args.exp_name, args.additional, args.expected_count)
