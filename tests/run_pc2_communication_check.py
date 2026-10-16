"""No-training integration: HIL-SERL RTC server + real PC2 + simulated NUC.

Run with the HIL-SERL, DROID, and openpi-client sources on PYTHONPATH.
Reuses DROID's local-only simulator; never opens a hardware robot endpoint.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.demo.droid_rtc_env import DroidRTCServerEnv
from scripts.tests import simulate_rtc_single_step as sim


class Config:
    IMAGE_SIZE = 128
    CONTROL_HZ = 10.
    MAX_EPISODE_LENGTH = 0
    RELATIVE_POSE = True
    HIL_SERL_TRANSLATION_DELTA_SCALE = .2
    HIL_SERL_ROTATION_DELTA_SCALE = .2
    DROID_TRANSLATION_DELTA_SCALE = .2
    DROID_ROTATION_DELTA_SCALE = .2
    CAMERA_MAPPING = {
        "exterior_0": "observation/exterior_image_0_left",
        "exterior_1": "observation/exterior_image_1_left",
        "wrist": "observation/wrist_image_left",
    }
    RTC_CAMERA_MAPPING = {"exterior_0": "e1_left", "exterior_1": "e2_left", "wrist": "w_left"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=8.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []

    @contextmanager
    def actor_server(directory, scenario):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        config = Config()
        config.POLICY_SERVER_URL = f"ws://127.0.0.1:{port}"
        handshake = []
        class AuditedServer(DroidRTCServerEnv):
            def _initialize(self, request):
                ack = super()._initialize(request)
                handshake.append({"kind": "initialize_ack", "time": time.monotonic(),
                                  "request": request, "response": ack})
                return ack

            def _infer(self, request):
                response = super()._infer(request)
                handshake.append({"kind": "infer", "time": time.monotonic(),
                    "request": {k: v for k, v in request.items() if k not in ("observation", "_raw_observation")},
                    "response": response})
                return response
        env = AuditedServer(config=config)
        handshake.append({"kind": "metadata", "time": time.monotonic(), "metadata": env._server_metadata()})
        received, errors = [], []
        stopped = threading.Event()
        def predict(obs):
            if scenario.policy_delay_s:
                time.sleep(scenario.policy_delay_s)
            # Exercise translation, rotation and signed close/hold/open labels.
            grip = (-1., 0., 1.)[(len(received) // 5) % 3]
            return np.array([.1, -.04, .02, .01, -.02, .03, grip]), "communication-test-no-training"
        env.set_policy(predict)
        def consume():
            try:
                env.reset()
                while not stopped.is_set():
                    _, _, done, _, info = env.step(np.zeros(7))
                    if info.get("transition_valid"):
                        received.append(info)
                    if done and not stopped.is_set():
                        env.reset()
            except Exception as error:
                if not stopped.is_set():
                    errors.append(repr(error))
        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        try:
            yield port
        finally:
            # Allow the independent feedback uploader and actor to drain.
            time.sleep(.3)
            stopped.set()
            env.close()
            thread.join(3)
            directory.parent.joinpath("actor_received.json").write_text(
                json.dumps(received, default=sim.json_default))
            directory.parent.joinpath("actor_errors.json").write_text(json.dumps(errors))
            directory.parent.joinpath("handshake.json").write_text(json.dumps(handshake, default=sim.json_default, indent=2))

    sim.dummy_server = actor_server
    cases = [sim.Scenario("hilserl_policy"), sim.Scenario("hilserl_hil", hil=True),
             sim.Scenario("hilserl_delayed", hil=True, policy_delay_s=.18)]
    from droid.evaluation.rtc_events import read_rtc_events
    for scenario in cases:
        directory = args.output / scenario.name
        print(f"RUN {scenario.name}", flush=True)
        report = sim.run_scenario(scenario, directory, args.duration)
        received = json.loads((directory / "actor_received.json").read_text())
        events = list(read_rtc_events(next((directory / "pc2").glob("*_rtc.jsonl"))))
        transitions = {e["command_id"]: e for e in events if e["type"] == "transition"}
        pose_errors, label_errors, intent_errors = [], [], []
        sources = {"POLICY": 0, "HUMAN": 0}
        for info in received:
            event = transitions[info["command_id"]]
            sources[info["source"]] += 1
            # Recover the submitted absolute target using the execution pre-observation,
            # rather than the earlier prediction or HIL sampling reference.
            obs_event = next(e for e in events if e["type"] == "observation" and e["obs_id"] == event["obs_id"])
            pose = np.asarray(obs_event["observation"]["robot_state"]["cartesian_position"])
            rotation = Rotation.from_euler("xyz", pose[3:])
            action = np.asarray(info["executed_policy_action"])
            delta = action[:6] * np.asarray(info["execution_action_scale"])
            xyz = pose[:3] + rotation.apply(delta[:3])
            rot = Rotation.from_rotvec(rotation.apply(delta[3:])) * rotation
            target = np.asarray(event["sent_target"])
            pose_errors.append(float(max(np.max(np.abs(xyz - target[:3])),
                np.max(np.abs((rot * Rotation.from_euler("xyz", target[3:6]).inv()).as_rotvec())))))
            label_errors.append(float(np.max(np.abs(np.asarray(info["learning_action"]) - event["learning_action"]))))
            np.testing.assert_allclose(info["execution_action_scale"], event["execution_action_scale"])
            if info["source"] == "HUMAN":
                np.testing.assert_array_equal(info["intervene_action"], action)
                intent_errors.append(float(np.max(np.abs(np.asarray(info["hil_action"]) - np.clip(event["hil_action"], -1, 1)))))
            if action[-1] != 0:
                assert target[-1] == float(action[-1] == -1)
        report["actor_received"] = sources
        report["actor_errors"] = json.loads((directory / "actor_errors.json").read_text())
        report["replay_target_max_error"] = max(pose_errors, default=0.)
        report["learning_label_max_error"] = max(label_errors, default=0.)
        report["hil_intent_max_error"] = max(intent_errors, default=0.)
        report["unique_received_commands"] = len({r["command_id"] for r in received})
        report["pc2_transition_count"] = len(transitions)
        eligible = {key for key, event in transitions.items() if event["source"] in ("POLICY", "HUMAN")
                    and event.get("pre_observation_valid") and event.get("submission_status") == "rpc_returned"}
        report["complete_motion_transitions"] = len(eligible)
        report["missing_complete_motion_commands"] = sorted(eligible - {r["command_id"] for r in received})
        report["gripper_labels_received"] = sorted({r["executed_policy_action"][-1] for r in received})
        handshake = json.loads((directory / "handshake.json").read_text())
        assert [h["kind"] for h in handshake[:3]] == ["metadata", "initialize_ack", "infer"]
        metadata, ack, first = handshake[:3]
        assert metadata["metadata"]["action_shape"] == [1, 7]
        assert metadata["metadata"]["policy_gripper_action_space"] == "signed_close_hold_open"
        assert ack["response"]["status"] == "initialized"
        for key in ("episode_id", "execution_action_scale", "action_dt", "chunk_size", "policy_gripper_action_space"):
            assert ack["request"][key] == ack["response"][key]
        first_execution = next(e for e in events if e["type"] == "execution" and e["source"] == "POLICY")
        first_exchange = next(h for h in handshake if h["kind"] == "infer"
                              and h["request"]["request_id"] == first_execution["request_id"])
        for key in ("episode_id", "control_epoch", "request_id"):
            assert first_exchange["request"][key] == first_exchange["response"][key] == first_execution[key]
        assert first_exchange["response"]["start_step"] == first_execution["control_step"]
        assert np.asarray(first_exchange["response"]["actions"]).shape == (1, 7)
        report["startup_handshake_passed"] = True
        report["first_action"] = {"request_id": first_execution["request_id"],
            "step": first_execution["control_step"], "wire": first_exchange["response"]["actions"],
            "target": first_execution["sent_target"].tolist(),
            "execution_action_scale": ack["response"]["execution_action_scale"]}
        first_motion = next(h for h in handshake if h["kind"] == "infer"
                            and np.any(np.asarray(h["response"]["actions"])[0, :6]))
        report["first_nonzero_policy_action"] = first_motion
        report["passed"] = (not report.get("error") and not report["invariant_failures"]
            and not report["actor_errors"] and sources["POLICY"] > 0
            and (not scenario.hil or sources["HUMAN"] > 0)
            and report["unique_received_commands"] == len(received)
            and not report["missing_complete_motion_commands"]
            and all(v < 2e-6 for v in pose_errors + label_errors + intent_errors))
        (directory / "cross_project_summary.json").write_text(json.dumps(report, indent=2))
        summaries.append(report)
        print(json.dumps(report), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2))
    if not all(r["passed"] for r in summaries):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
