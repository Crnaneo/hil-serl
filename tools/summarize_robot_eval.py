#!/usr/bin/env python3
"""Summarize saved evaluations and optional human review. Never accesses a robot."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def summarize(path, annotations=None):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    header = next(r for r in records if r["record_type"] == "run")
    if header.get("mode") != "evaluation":
        raise ValueError("Expected an evaluation journal, not mixed training episodes")
    rows = [r for r in records if r["record_type"] == "episode"]
    if len({r["trial_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate trial_id in evaluation journal")
    reviewed = {}
    if annotations:
        with Path(annotations).open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("run_id") != header["run_id"]:
                    raise ValueError("Review run_id does not match this evaluation")
                key = row["trial_id"]
                if key in reviewed:
                    raise ValueError(f"Duplicate reviewed trial: {key}")
                if row["human_success"] not in {"", "0", "1"}:
                    raise ValueError("human_success must be 0, 1, or blank (unknown)")
                reviewed[key] = None if row["human_success"] == "" else row["human_success"] == "1"
        if set(reviewed) - {r["trial_id"] for r in rows}:
            raise ValueError("Review contains unknown trials")
    autonomous = [r for r in rows if r["intervention_steps"] == 0]
    human_known = [r for r in autonomous if reviewed.get(r["trial_id"]) is not None]
    successful = [r for r in human_known if reviewed[r["trial_id"]]]
    plan = next((r["trials"] for r in records if r["record_type"] == "evaluation_plan"), [])
    rate = lambda count, total: count / total if total else None
    return {
        "run": header, "planned_trials": len(plan), "completed_trials": len(rows),
        "incomplete_trials": len(plan) - len(rows),
        "assisted_trials": len(rows) - len(autonomous), "autonomous_trials": len(autonomous),
        # An assisted trial is not an autonomous success; do not improve the
        # headline rate by excluding hard trials that needed intervention.
        "recorded_autonomous_success_rate": rate(sum(r["recorded_success"] for r in autonomous), len(rows)),
        "recorded_success_rate_in_unassisted_subset": rate(sum(r["recorded_success"] for r in autonomous), len(autonomous)),
        "human_reviewed_autonomous_trials": len(human_known),
        "human_reviewed_autonomous_success_rate": (rate(len(successful), len(rows))
                                                    if len(human_known) == len(autonomous) else None),
        "human_review_complete": bool(rows) and len(human_known) == len(autonomous),
        "human_success_mean_steps": mean(r["valid_steps"] for r in successful) if successful else None,
        "human_success_mean_seconds": mean(r["elapsed_s"] for r in successful) if successful else None,
        "autonomous_timeout_count": sum(r.get("termination_reason") == "local_horizon_reached" for r in autonomous),
        "autonomous_operator_stop_count": sum(r.get("termination_reason") == "operator_stop" for r in autonomous),
        "layouts": sorted({r["layout_id"] for r in rows}),
    }


def write_review_template(path, destination):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    with Path(destination).open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "trial_id", "human_success", "notes"])
        for row in records:
            if row["record_type"] == "episode":
                writer.writerow([row["run_id"], row["trial_id"], "", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal")
    parser.add_argument("--annotations")
    parser.add_argument("--review-template")
    args = parser.parse_args()
    if args.review_template:
        write_review_template(args.journal, args.review_template)
    print(json.dumps(summarize(args.journal, args.annotations), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
