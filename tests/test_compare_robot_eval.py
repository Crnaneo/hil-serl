import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_robot_eval as cre  # noqa: E402

PLAN = [{"trial_id": f"{L}-{i}", "layout_id": L, "placement": ""} for i in (1, 2) for L in ("L", "R")]


def journal(tmp_path, name, outcomes, horizon=130, deterministic=False):
    """outcomes: trial_id -> (termination_reason, recorded_success, intervention_steps, valid_steps)."""
    rows = [{"record_type": "run", "run_id": name, "mode": "evaluation", "max_episode_length": horizon,
             "eval_deterministic": deterministic, "mask_semantics_version": "v1", "discount": 0.99,
             "classifier_version": "c", "checkpoint": name},
            {"record_type": "evaluation_plan", "run_id": name, "trials": PLAN}]
    for t, (reason, ok, inter, steps) in outcomes.items():
        layout = t.split("-")[0]
        rows.append({"record_type": "episode", "run_id": name, "trial_id": t, "layout_id": layout, "placement": "",
                     "termination_reason": reason, "recorded_success": ok, "intervention_steps": inter,
                     "valid_steps": steps, "elapsed_s": steps / 10, "autonomous": inter == 0})
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def test_every_trial_has_one_outcome_and_steps_come_from_successes(tmp_path):
    a = journal(tmp_path, "a", {"L-1": ("classifier_success", True, 0, 80), "R-1": ("mark_failure", False, 0, 20),
                                "L-2": ("local_horizon_reached", False, 0, 130)})  # R-2 missing
    b = journal(tmp_path, "b", {"L-1": ("classifier_success", True, 0, 60), "R-1": ("classifier_success", True, 0, 100),
                                "L-2": ("operator_stop", False, 0, 50), "R-2": ("classifier_success", True, 5, 90)})
    out = cre.compare([cre.load(a), cre.load(b)])
    ra, rb = out["runs"]
    assert ra["outcomes"] == {"success": 1, "task_failure": 1, "timeout": 1, "operator_stop": 0, "other_end": 0,
                              "assisted": 0, "missing": 1}
    assert rb["outcomes"]["assisted"] == 1 and rb["outcomes"]["success"] == 2  # assisted success is not autonomous
    assert ra["success_steps_median"] == 80 and rb["success_steps_median"] == 80
    assert ra["autonomous_success_rate"] == 0.25 and rb["success_by_layout"] == {"L": "1/2", "R": "1/2"}
    assert out["paired_success"] == {"both": 1, "only_first": 0, "only_second": 1, "neither": 2}


def test_unmatched_deadline_or_mode_is_refused(tmp_path):
    a = journal(tmp_path, "a", {"L-1": ("classifier_success", True, 0, 80)})
    b = journal(tmp_path, "b", {"L-1": ("classifier_success", True, 0, 80)}, horizon=200)
    with pytest.raises(SystemExit):
        cre.compare([cre.load(a), cre.load(b)])
    c = journal(tmp_path, "c", {"L-1": ("classifier_success", True, 0, 80)}, deterministic=True)
    with pytest.raises(SystemExit):
        cre.compare([cre.load(a), cre.load(c)])
