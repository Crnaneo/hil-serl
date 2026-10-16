"""Resume a prepared demo batch, preserving and verifying all retained rows.

Run again after interruption: an existing 19/20 cache is resumed as-is.
By default Space marks success; pass --use-classifier to enable the classifier.
"""

import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

from prepare_demo_resume import content_digest, seed_cache, split_episodes


def validate_prefix(rows, plan):
    count = len(split_episodes(rows))
    if not plan["base_count"] <= count <= plan["target_count"]:
        raise ValueError(f"Unexpected episode count {count}")
    prefix = rows[:plan["base_transitions"]]
    if content_digest(prefix) != plan["base_digest"]:
        raise ValueError("Retained episodes differ from the prepared 18; refusing to proceed")
    return count


def completed_file(folder, plan):
    matches = []
    for path in sorted(folder.glob(f"{plan['exp_name']}_{plan['target_count']}_demos_*.pkl")):
        rows = pickle.loads(path.read_bytes())
        if validate_prefix(rows, plan) == plan["target_count"]:
            matches.append(path)
    if len(matches) > 1:
        raise ValueError("More than one completed batch found; inspect before continuing")
    return matches[0] if matches else None


def collect(plan_path, use_classifier=False):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    folder = plan_path.parent
    base = Path(plan["base_path"])
    archived_base = folder / "backups" / (base.name + ".bak")
    if not base.exists() and archived_base.exists():
        base = archived_base
        plan["base_path"] = str(base)
    rows = pickle.loads(base.read_bytes())
    if validate_prefix(rows, plan) != plan["base_count"]:
        raise ValueError("Retained base dataset has the wrong count")
    result = completed_file(folder, plan)
    if result is None:
        cache_path = Path(plan["cache_path"])
        if not cache_path.exists():
            seed_cache(cache_path, rows, plan["exp_name"])
        cache = pickle.loads(cache_path.read_bytes())
        count = validate_prefix(cache["transitions"], plan)
        if cache["exp_name"] != plan["exp_name"] or cache["success_count"] != count:
            raise ValueError("Resume cache metadata does not match its episodes")
        if count < plan["target_count"]:
            print(f"Preserving {plan['base_count']} base episodes; resuming {count}/{plan['target_count']}. "
                  f"Collect {plan['target_count'] - count} more successful episodes.", flush=True)
            recorder = Path(__file__).resolve().with_name("record_demos.py")
            subprocess.run([sys.executable, str(recorder), f"--exp_name={plan['exp_name']}",
                            f"--successes_needed={plan['target_count']}", "--load_cache",
                            "--use_classifier" if use_classifier else "--nouse_classifier"],
                           cwd=folder.parent, check=True)
            result = completed_file(folder, plan)
            if result is None:
                raise RuntimeError("Recorder exited without a verified complete batch")
        else:
            # A full cache can remain if the recorder was interrupted during final saving.
            from prepare_demo_resume import save_pickle
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            result = folder / f"{plan['exp_name']}_{count}_demos_{timestamp}.pkl"
            if result.exists():
                raise FileExistsError(result)
            save_pickle(result, cache["transitions"])
            validate_prefix(pickle.loads(result.read_bytes()), plan)
            cache_path.unlink()
    # Keep the 18-episode base as a backup, avoiding duplicate rows in *.pkl training globs.
    if base.parent == folder:
        archive = folder / "backups" / (base.name + ".bak")
        archive.parent.mkdir(exist_ok=True)
        if archive.exists():
            raise FileExistsError(archive)
        os.replace(base, archive)
        plan["base_path"] = str(archive)
    plan["completed_path"] = str(result)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Complete: {plan['target_count']} episodes. Retained prefix verified unchanged.\n{result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().parent / "demo_data/demo_top_up.json")
    parser.add_argument("--use-classifier", action="store_true")
    args = parser.parse_args()
    collect(args.plan, args.use_classifier)
