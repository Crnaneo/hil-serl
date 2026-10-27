#!/usr/bin/env python3
"""Compare saved fixed-layout evaluations of two or more policies. Never accesses a robot.

    python tools/compare_robot_eval.py A.jsonl[:review_A.csv] B.jsonl[:review_B.csv] [...]

Each journal is one policy's evaluation (train_rlpd.py --eval_checkpoint_step, mode "evaluation").
The comparison is refused unless the runs used the same plan (trial ids and layouts), deadline
(max_episode_length), execution mode (eval_deterministic) and mask semantics; a different
classifier version is reported. Every planned trial is counted in exactly one outcome, so success,
task failure, timeout, operator stop, assisted and missing trials are read together; completion
steps and seconds come from successful autonomous trials only (a quick failure is not a quick
completion). Success uses the human review when one is given for every autonomous trial.
Counts and Wilson 95% intervals are descriptive; no pass threshold is applied.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from summarize_robot_eval import summarize

MATCH = ("max_episode_length", "eval_deterministic", "mask_semantics_version", "discount")
OUTCOMES = ("success", "task_failure", "timeout", "operator_stop", "other_end", "assisted", "missing")


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def load(spec):
    path, _, review = spec.partition(":")
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    header = next(r for r in records if r["record_type"] == "run")
    plan = next((r["trials"] for r in records if r["record_type"] == "evaluation_plan"), [])
    episodes = {r["trial_id"]: r for r in records if r["record_type"] == "episode"}
    summary = summarize(path, review or None)  # validates mode, duplicate trials and the review file
    reviewed = None
    if review and summary["human_review_complete"]:
        import csv
        with open(review, newline="") as f:
            reviewed = {r["trial_id"]: r["human_success"] == "1" for r in csv.DictReader(f) if r["human_success"] != ""}
    return dict(path=path, header=header, plan=plan, episodes=episodes, summary=summary, reviewed=reviewed)


def outcome(ep, reviewed):
    if ep is None:
        return "missing"
    if ep.get("intervention_steps", 0) > 0:
        return "assisted"
    success = reviewed[ep["trial_id"]] if reviewed is not None else bool(ep.get("recorded_success"))
    if success:
        return "success"
    reason = ep.get("termination_reason")
    return {"mark_failure": "task_failure", "local_horizon_reached": "timeout",
            "operator_stop": "operator_stop"}.get(reason, "other_end")


def compare(runs):
    first = runs[0]
    plan_key = lambda r: [(t["trial_id"], t["layout_id"]) for t in r["plan"]]
    problems = []
    for r in runs[1:]:
        if plan_key(r) != plan_key(first):
            problems.append(f"{r['path']}: evaluation plan differs from {first['path']}")
        for k in MATCH:
            if r["header"].get(k) != first["header"].get(k):
                problems.append(f"{r['path']}: {k} {r['header'].get(k)!r} != {first['header'].get(k)!r}")
    if problems:
        raise SystemExit("not a matched comparison:\n  " + "\n  ".join(problems))
    notes = [f"{r['path']}: classifier_version differs" for r in runs[1:]
             if r["header"].get("classifier_version") != first["header"].get("classifier_version")]
    trials = [t["trial_id"] for t in first["plan"]]
    layouts = sorted({t["layout_id"] for t in first["plan"]})
    layout_of = {t["trial_id"]: t["layout_id"] for t in first["plan"]}
    out = {"matched_on": {k: first["header"].get(k) for k in MATCH}, "planned_trials": len(trials), "notes": notes, "runs": []}
    per_trial = []
    for r in runs:
        oc = {t: outcome(r["episodes"].get(t), r["reviewed"]) for t in trials}
        per_trial.append(oc)
        succ = [r["episodes"][t] for t in trials if oc[t] == "success"]
        counts = {o: sum(v == o for v in oc.values()) for o in OUTCOMES}
        out["runs"].append(dict(
            path=r["path"], checkpoint=r["header"].get("checkpoint"), success_source="human review" if r["reviewed"] is not None else "recorded",
            outcomes=counts, autonomous_success_rate=round(counts["success"] / len(trials), 3) if trials else None,
            autonomous_success_wilson95=wilson(counts["success"], len(trials)),
            success_by_layout={L: f"{sum(oc[t] == 'success' for t in trials if layout_of[t] == L)}/"
                                  f"{sum(layout_of[t] == L for t in trials)}" for L in layouts},
            success_steps_median=median(e["valid_steps"] for e in succ) if succ else None,
            success_seconds_median=round(median(e["elapsed_s"] for e in succ), 2) if succ else None))
    if len(runs) == 2:
        a, b = per_trial
        out["paired_success"] = {"both": sum(a[t] == b[t] == "success" for t in trials),
                                 "only_first": sum(a[t] == "success" != b[t] for t in trials),
                                 "only_second": sum(b[t] == "success" != a[t] for t in trials),
                                 "neither": sum(a[t] != "success" and b[t] != "success" for t in trials)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="journal.jsonl or journal.jsonl:review.csv")
    args = ap.parse_args()
    if len(args.runs) < 2:
        raise SystemExit("give at least two evaluation journals")
    print(json.dumps(compare([load(s) for s in args.runs]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
