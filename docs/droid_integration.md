# DROID × HIL-SERL integration

`examples/experiments/demo` now runs as a DROID-compatible policy server. DROID
owns the robot, cameras, HIL controller, action submission, and 10 Hz timing;
HIL-SERL owns inference, reward inference, replay buffers, and learning.

## Control sequence

The control path is strictly serialized:

1. DROID captures and pushes observation `obs_t`.
2. DROID blocks waiting for an action.
3. HIL-SERL converts the observation and runs the current policy.
4. HIL-SERL returns one action with shape `(1, 7)`.
5. DROID submits the target and sleeps for the remainder of the 10 Hz period.
6. DROID pushes `obs_t+1`.

On the HIL-SERL side, `reset()` waits for the first request. `step(action_t)`
replies to that request and blocks until `obs_t+1`, preserving the Gym
transition alignment used by the existing actor and replay code.

The DROID policy client must use `exec_horizon=1`,
`control_hz=10`, `action_space=cartesian_velocity`, and
`hil_drive_master=false`. The last setting only disables mirroring Cartesian
policy targets back to the HIL master arm; joint-position intervention
execution remains enabled.

## Wire protocol

The server listens on `ws://0.0.0.0:8000` by default. Override it with:

```bash
export HIL_SERL_POLICY_SERVER_URL=ws://0.0.0.0:8083
```

Immediately after connecting, the server sends a binary MessagePack metadata
frame encoded with the same ndarray representation as
`openpi_client.msgpack_numpy`. It advertises 128×128 images, a one-step
execution horizon, and a `(1, 7)` Cartesian action.

Each DROID request must contain:

- `endpoint`: fixed string `"action"`
- `session_id`
- `observation/cartesian_position`: `(6,)`, base-frame xyz + XYZ Euler angles
- `observation/gripper_position`: `(1,)`, DROID convention 0=open, 1=closed
- `observation/force_torque`: `(6,)`, force followed by torque
- `observation/hil_mode_code`: `(1,)`, previous step, 0=policy and 1=HIL
- `observation/exterior_image_0_left`: RGB uint8
- `observation/exterior_image_1_left`: RGB uint8
- `observation/wrist_image_left`: RGB uint8

The response is:

```python
{
    "actions": np.ndarray,  # float32 (1, 7)
    "server_timing": {"request_to_action_ms": float},
}
```

Wire-action layout is:

```text
[dx_base, dy_base, dz_base, drx_base, dry_base, drz_base, gripper_position]
```

The neural policy and replay buffer retain HIL-SERL's EEF-frame convention.
For the orientation `R_base_eef` contained in `s_t`, the adapter computes:

```text
delta_eef = a_policy * [0.01 m, 0.06 rad]
delta_base.translation = R_base_eef * delta_eef.translation
delta_base.rotation    = R_base_eef * delta_eef.rotation
a_droid = delta_base / [0.075 m, 0.15 rad]
```

The same rotation is applied to linear and angular components. Intervention
transitions use the inverse transform at `s_t`, so their replay action is also
EEF-frame. The action actually sent to DROID remains base-frame as required by
`cartesian_velocity`.

DROID's first six wire values are normalized to `[-1, 1]`. Translation and
rotation are each additionally constrained to unit L2 norm, matching
`RobotIKSolver.cartesian_velocity_to_delta`, which applies these limits:

- translation: DROID full scale `1.0 -> 0.075 m`, nominally 1.125 m/s;
- rotation: DROID full scale `1.0 -> 0.15 rad`, nominally 2.25 rad/s.

Those nominal velocities come from DROID's internal 15 Hz IK conversion. The
outer policy request cadence is independently configured to 10 Hz.

With the default HIL-SERL scales, policy full-scale translation maps to only
`0.01/0.075 = 0.1333` of DROID translation range, and policy full-scale
rotation maps to `0.06/0.15 = 0.4` of its rotation range. This prevents normal
policy output from repeatedly saturating DROID's IK clip. Both policy and
DROID scales are explicit configuration values. Replay stores the normalized
EEF action corresponding to the command actually sent after any DROID
group-norm limiting.

DROID represents rotational deltas through XYZ Euler components. The adapter
treats the three small rotational components as a vector while changing
frames. This agrees with angular-twist semantics to first order; rotations do
not commute exactly, so the approximation should remain inside DROID's
0.15-rad per-step rotational bound.

Internally, the learned gripper action remains the HIL-SERL three-way command:
`-1=close`, `0=hold`, `+1=open`. Before the response is sent it is converted to
DROID's absolute gripper target: `close -> 1`, `open -> 0`, and `hold -> the
current measured gripper position`.

## Policy observation

The policy receives three 128×128 RGB images and a 19-dimensional
proprioceptive vector:

- end-effector pose: 6 values;
- end-effector twist: 6 reserved values, currently all zero;
- force: 3 values;
- torque: 3 values;
- gripper position: 1 value.

The pose is expressed relative to the first end-effector pose of the current
DROID session. Relative translation is expressed in the reset frame and
relative rotation is XYZ Euler, matching the ego-centric intent of HIL-SERL.
Force and torque retain the coordinate frame and tare behavior of the DROID
request.

`observation/hil_mode_code` is control metadata rather than a neural-network
input. When `obs_t+1` reports HIL mode, HIL-SERL reconstructs the action that
produced the transition from the measured Cartesian pose/gripper change. The
transition is inserted into both the online and intervention replay buffers.

## Markov alignment and 10 Hz deadline

The transition builder never performs a second observation read. It holds the
request containing `s_t`, sends `a_t` exactly once, and does not return from
`step(a_t)` until the next client request arrives. Consequently the replay
tuple is exactly `(s_t, a_t, s_{t+1})`. A disconnect after `a_t` but before a
next observation produces `transition_valid=false`, and that incomplete tuple
is not stored.

DROID starts its 100 ms deadline immediately before acquiring `s_t`. In the
current DROID loop its sleep is:

```text
sleep_t = max(0, 100 ms
                 - observation_t
                 - request/network/inference_t
                 - action_postprocess_t
                 - robot_submit_t
                 - writer/logging_t)
```

Therefore the theoretical maximum time remaining after the policy response is
just under 100 ms. The time actually available after the robot command has
been submitted is smaller. A conservative per-step value can be computed from
DROID's adjacent saved timestamps as:

```text
robot_execution_budget_t = next_step_start - control_end_t
```

The response also reports `request_to_action_ms`, `control_period_ms=100`, and
`pre_client_budget_remaining_ms = max(0, 100-request_to_action_ms)`. The latter
is only an upper bound: client decoding, HIL selection, command submission,
and logging must still fit inside it.

The existing DROID loop sleeps only when total elapsed time is below 100 ms.
Thus it maintains 10 Hz when every step meets the deadline, but a blocking
policy response longer than the remaining budget makes that step overrun; it
does not provide a hard real-time guarantee or catch up afterward.

## Episode and reward lifecycle

DROID owns physical episode start/end. A WebSocket connection change or a new
`session_id` ends the HIL-SERL episode. The final command of a disconnected
session has no `next_observation`, so it is deliberately not inserted into
replay.

The reward classifier runs on HIL-SERL. Its first positive detection in a
session emits reward 1 with bootstrap mask 0. It doesn't close the DROID
connection; DROID remains responsible for safely ending and resetting the
physical rollout.

## End-to-end data and training workflow

Only one HIL-SERL process should listen on the policy-server port at a time.
For every collection, test, actor, or evaluation command below, start that
process first and then start DROID with:

```text
exec_horizon=1
control_hz=10
action_space=cartesian_velocity
hil_drive_master=false
```

Each physical rollout is one DROID `session_id`. End the DROID session after
success/failure and start a new rollout to create the next HIL-SERL episode.

The classifier collection and training scripts use their working directory
for `classifier_data/` and `classifier_ckpt/`. Run them from `examples/` so
the checkpoint lands at the location used by the demo configuration:

```bash
cd examples

# 1. Collect outcome-labelled frames. At the end of each DROID session,
#    answer 1 (success), 0 (failure), or s (skip).
PYTHONPATH=.:../serl_launcher python record_success_fail.py \
  --exp_name=demo --successes_needed=200 --positive_tail_frames=10

# 2. Train the three-camera reward classifier.
PYTHONPATH=.:../serl_launcher python train_reward_classifier.py \
  --exp_name=demo

# 3. Optional online classifier validation. It sends only zero Cartesian
#    commands and holds the current gripper while DROID advances frames.
PYTHONPATH=.:../serl_launcher python test_reward_classifier.py \
  --exp_name=demo --threshold=0.8

# 4. Record successful HIL demonstrations with the trained classifier.
PYTHONPATH=.:../serl_launcher python record_demos.py \
  --exp_name=demo --successes_needed=20
```

Return to the repository root for RLPD. Start the learner and actor in
separate processes, and pass the newly recorded DROID demonstration pickle:

Start the learner as before, using only demonstrations recorded with this new
19-D/three-camera/Cartesian schema:

```bash
cd ..
PYTHONPATH=examples:serl_launcher python examples/train_rlpd.py \
  --learner --exp_name=demo \
  --checkpoint_path=/path/to/new_run \
  --demo_path=examples/demo_data/<new-droid-demo>.pkl
```

Start the actor/policy server:

```bash
PYTHONPATH=examples:serl_launcher python examples/train_rlpd.py \
  --actor --exp_name=demo \
  --checkpoint_path=/path/to/new_run \
  --ip=<learner-ip>
```

For checkpoint evaluation, start the same policy server with
`--eval_checkpoint_step` and then start one DROID rollout per requested
evaluation episode:

```bash
PYTHONPATH=examples:serl_launcher python examples/train_rlpd.py \
  --actor --exp_name=demo \
  --checkpoint_path=/path/to/new_run \
  --eval_checkpoint_step=<checkpoint-step> --eval_n_trajs=20
```

Old joint-state/two-camera checkpoints and pickle buffers are intentionally
incompatible with this observation/action schema.

## Required DROID 7-D response compatibility

The current desktop `droid-infra` working tree supports
`cartesian_velocity`, but its WebSocket response validator still requires
`(*, 8)` and assumes a padding value before the gripper. To consume this
server's required `(1, 7)` response, DROID must consistently use the final
element as the Cartesian gripper target:

- validate Cartesian responses as `(*, 7)`;
- pass Cartesian actions directly to `RobotEnv.step`;
- use index 6 (or `action[-1]`) for the gripper;
- keep 8-D handling only for joint action spaces and HIL joint-position
  intervention actions.

Until those DROID-side points are synchronized, its current validator will
reject the server response before execution.
