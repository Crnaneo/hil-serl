# HIL-SERL ↔ DROID PC2 communication report

Tested on 16 October 2026 (Asia/Singapore).

**Verdict: the current working trees are usable together for no-training,
single-action RTC communication with simulated hardware.** Startup negotiation,
policy actions, HIL takeover/return, feedback, and action-label consistency passed.
Physical FR3 deployment and learned-policy performance remain unverified.

## What actually ran

- HIL-SERL `DroidRTCServerEnv`: real binary MessagePack WebSocket server,
  deterministic seven-dimensional policy callback, and an actor thread consuming
  `reset()`/`step()` feedback. No learner, optimizer, checkpoint, or training ran.
- DROID `OpenPIJointPositionPolicy` and `run_openpi_rollout`: real PC2 RTC
  initialization, inference, scheduling, HIL arbitration, event journal, and
  independent feedback uploader.
- A separate fake NUC process over local ZeroRPC IPC, using DROID's production
  `CartesianImpedanceRobot` Python backend and production RobotEnv submission
  methods. The simulator loads those methods from source to avoid camera SDK
  imports. Synthetic camera images and SpaceMouse input were used.
- The native Franka controller was replaced by a simple first-order Cartesian
  plant. It is not a robot dynamics simulator and does not verify libfranka,
  contact forces, real gripper motion, or hard real-time control.

The reusable harness is [run_pc2_communication_check.py](../tests/run_pc2_communication_check.py).
It reuses the existing fake NUC in `droid-infra/scripts/tests/simulate_rtc_single_step.py`.
No modifications to the DROID checkout were needed. Existing HIL-SERL changes
were retained. Checkout bases: HIL-SERL `5467f46`, DROID `fb6f2b5`; results apply
to the current local working trees, including their uncommitted changes.

## Results

Each rollout ran for eight seconds after PC2 entered its running phase.

| Scenario | PC2 policy / HUMAN submissions | Complete motion transitions received by actor | Worker median interval | Result |
| --- | ---: | ---: | ---: | --- |
| Policy only | 77 / 0 | 76 / 76 | 99.97 ms | Pass |
| Policy with HIL takeover and return | 33 / 33 | 59 / 59 | 99.92 ms | Pass |
| HIL with 180 ms inference delay | 17 / 35 | 46 / 46 | 99.82 ms | Pass |

All complete, acknowledged POLICY/HUMAN transitions in the journal arrived once
at the actor. Submitted command counts are larger because some commands lack a
completed transition at an authority boundary or shutdown. HOLD transitions are
deliberately excluded from replay: 3, 9, and 25 respectively in these scenarios.
No command target mismatch, duplicate motion slot, stale epoch submission,
policy submission during human authority, or native-simulator adoption mismatch
was found.

The delayed scenario illustrates a throughput limit: valid policy commands
within policy epochs averaged **4.67 Hz**, while HIL commands remained **10.00 Hz**.
PC2 continued scheduled worker activity and issued holds as needed. A 10 Hz
worker does not imply 10 Hz fresh policy commands when inference takes 180 ms.
These short local runs do not establish network or timing reliability on two PCs.

The targeted suites passed **64 tests and 28 subtests**, covering RTC ingress,
startup rejection, scale negotiation, signed gripper behavior, real PC2 codec,
image consistency, worker feedback, and cross-repository pose conversion.
An earlier combined test invocation used the wrong working directory for four
DROID CLI fixtures; rerunning from DROID's root resolved those fixture errors.
The initial socket restriction was resolved by running local listeners with
the required sandbox permission.

## Handshake and first action

All three rollouts explicitly recorded and checked this order:

1. Receive server metadata: `(1,7)` action shape, supported chunk size `1`,
   `droid_rtc_observation_reference_v1`, signed close/hold/open gripper convention.
2. Send `rtc_initialize` and receive `status=initialized`. The acknowledged
   episode, six-element execution scale, action interval, chunk size, and gripper
   convention exactly match the initialization request.
3. Send first `rtc_infer`. Its response retains episode, epoch, and request ID.
4. Decode and submit the first POLICY action at the returned start step (step 4
   in these runs), with matching request identity and action shape.

The negotiated test execution scale was `[0.02,0.02,0.02,0.02,0.02,0.02]`,
translation in metres and rotation in radians, with `action_dt=0.1`.
The metadata's static `0.2` compatibility bounds did not override this scale.

The first wire action was `[0,0,0,0,0,0,0]`, decoded to unchanged pose
`[0.5,0,0.4,0,0,0]` and held gripper endpoint `0.4`. This is expected while
the actor is entering/resetting its episode. Subsequent nonzero responses used
`[0.1,-0.04,0.02,0.01,-0.02,0.03,g]`; the policy-only run exercised
`g=-1,0,+1`. Request/response records are saved in each `handshake.json`.

## Action and data semantics

- Policy actions are normalized EEF-frame increments. HIL-SERL rotates the
  Cartesian components into the base frame; PC2 multiplies by the negotiated
  physical scale and composes against the frozen request pose. They are not
  interpreted as physical velocities despite the `cartesian_velocity` option.
- Rotations use rotation-vector composition, rather than Euler-angle addition.
- Gripper `-1=close`, `0=hold`, `+1=open`; endpoint coordinates use
  `1=closed`, `0=open`. Hold preserves the previous submitted endpoint. Both
  close/open targets and hold behavior passed dedicated contract tests.
- HIL input is mapped through DROID's actual SpaceMouse threshold/exponent
  code. Its normalized intent is retained separately from the executed-command
  label; the actor's `intervene_action` reconstructs the actual submitted target.
- Delayed policy labels are re-expressed relative to the execution observation,
  preserving the same absolute target. Across all received samples, the largest
  reconstructed translation-component/rotation-vector-component error was
  **5.95×10⁻¹⁰** (metres/radians). Learning-label and HIL-intent differences
  stayed below **2.93×10⁻⁸**, consistent with float32 conversion.
- The real-client contract test verified identical RGB/padded camera images
  between inference and feedback paths, including raw BGRA input. Scale, episode,
  command, and observation identities were preserved. Feedback ACK signifies
  ingress receipt, not physical adoption or a learner update.

## Reproduce and deployment limits

Use the existing `hilserl` Python environment. Missing `pytest`, `gevent`, and
`zerorpc` dependencies were installed under `/tmp/hil-serl-communication-deps`;
this temporary directory must be recreated if removed.

From the HIL-SERL root:

```sh
PYTHONPATH=/tmp/hil-serl-communication-deps:examples:serl_launcher:tests:/Users/dck/Desktop/droid-infra:/Users/dck/Desktop/cache/wx250s-openpi-client/openpi-client/src \
  /Users/dck/miniconda3/envs/hilserl/bin/python tests/run_pc2_communication_check.py \
  --output artifacts/communication_check/new_run --duration 8
```

Use a fresh output directory per run. Local socket binding and IPC must be
permitted. All test endpoints are loopback/IPC; the fake NUC refuses a hardware
robot address. The test processes were stopped after completion.

Machine-readable results and handshake traces are under
`artifacts/communication_check/audited_rollouts/`; suite output is
`artifacts/communication_check/contract_tests.log`.

For deployment, retain `chunk_size=1`, 10 Hz control, matching raw/policy camera
selection, and explicit initialization with the intended execution scale. The
test camera IDs and synthetic policy are harness settings. Real cameras, actual
HID input, NUC native-controller build, robot calibration, and physical action
directions still require hardware validation. Multi-action RTC chunks and actual
learning were outside this check.
