# DROID × HIL-SERL integration

`examples/experiments/demo` defaults to the current DROID **RTC single-action
mode (`chunk_size=1`)**. DROID owns sensing, HIL arbitration, future execution
slots, and the native impedance controller. HIL-SERL independently serves
predictions and consumes actual-command feedback for reward/replay/learning.

## Current RTC setup

Start the usual demo recorder or actor; no extra HIL-SERL RTC flag is needed.
On PC2 select `cartesian_velocity`, `control_hz=10`, and this RTC configuration
(also available as DROID's `config/fr3/rtc_single_step.json`):

```json
{"enabled": true, "chunk_size": 1, "t1": 0.1, "t2": 0.1, "t3": 0.1, "x": 0.3}
```

PC2 determines this rollout's physical action scale; HIL-SERL accepts it without
comparing against `EnvConfig.ACTION_SCALE`. `exec_horizon=1` does not replace RTC `chunk_size=1`.
The server explicitly rejects H>1, nonzero `expected_delay_steps`, past execution
slots, invalid scales, or a different action/reference protocol.

Before sensing/inference/HIL execution starts, DROID sends on the inference
WebSocket:

```json
{"message_type":"rtc_initialize","rtc_protocol":"droid_rtc_observation_reference_v1",
 "episode_id":"ROLLOUT_ID","execution_action_scale":[0.01,0.01,0.01,0.06,0.06,0.06],
 "action_dt":0.1,"chunk_size":1,"policy_gripper_action_space":"signed_close_hold_open"}
```

The server advertises `rtc_initialization_protocol=droid_rtc_initialize_v1`,
responds with `status=initialized`, and echoes every contract field, including
the scale and initialization protocol. `execution_action_scale` is six finite
positive values `[st,st,st,sr,sr,sr]`, translation in metres and rotation in radians.
The same episode's requests/feedback must agree with its initialized scale;
another episode may choose different values. Initialization retries are idempotent.
Older senders with explicit per-message scales can still establish the contract
on their first inference/feedback message. Missing both initialization and a
declared scale is an error; HIL-only sessions never guess a local default.

The static source-scale fields in handshake metadata remain stable compatibility
fields declaring full normalized action bounds. They do not determine this
rollout's execution scale. Both `rtc_infer.execution_action_scale` and the
`execution_action_scale` on every feedback event carry DROID's actual scale.
Converters retain each message's scale, so another connection/episode cannot
change the normalization of an in-flight prediction or queued transition.

`DroidRTCServerEnv` advertises `droid_rtc_observation_reference_v1`,
`rtc_conditioning=prefix_and_delay`, `rtc_delta_reference=chunk_observation_v1`,
and `supported_chunk_sizes=[1]`. H=1's only generated slot is after the latency
budget, so its immutable prefix is empty and `expected_delay_steps=0`.
This uses the existing pixel Hybrid SAC generator for that single slot; it
does not support multi-action RTC prefix conditioning.

Inference requests use `message_type=rtc_infer` and a nested `observation`.
The independent inference callback reads an immutable actor/learner policy
snapshot, flattens/stacks the request's own observation, and returns `(1,7)`.
Episode, epoch, request ID, `action_dt`, and `plan_start_step` are preserved.
All six Cartesian deltas are decoded against **that request's fixed reference
pose**, never the observation at response or execution time. HIL-SERL rotates
EEF-frame policy deltas into the base frame and clips components to `[-1,1]`,
including after rotation. Policy values are never sent in physical units or
multiplied by the old fixed scale. DROID forms the absolute target using
`clip(wire_action[:6]) * execution_action_scale` and the frozen observation pose;
rotations compose as rotation vectors. The configured workspace limit is retained.
There is no additional unit-vector norm projection. It never predicts or returns `action_references`.

The seventh wire dimension now uses `policy_gripper_action_space=signed_close_hold_open`:
`-1=close`, `0=hold`, `+1=open`. DROID resolves hold against the last actually
submitted gripper endpoint. In particular, a close followed by hold does not
replace its target with a transient measured opening.

## RTC feedback and replay

The server advertises `rtc_feedback_protocol=droid_rtc_events_v1`. DROID opens
a second WebSocket for `rtc_feedback`; it neither closes nor waits for the
inference connection. ACK means `ingress_received`, not a completed learner
update. PC2's journal remains the durable retry source. Event IDs are deduplicated
in memory (last 32,768); observation references resolve against a bounded cache
of the last 512 converted observations. An unresolved reference, malformed
command label, or full actor queue fails ingress explicitly without ACK.
Restarting the server requires a fresh rollout or replaying the journal's
observation definitions before their references.

Feedback WebSocket closure, including cancellation without a close frame,
ends the current local episode with an invalid boundary transition. It does
not latch an ingress error or close the inference socket; a new feedback
connection can resume after reset. A genuine malformed event or queue failure
still stops collection, with the original exception included in the message.

Only `transition` events for actual `POLICY`/`HUMAN` submissions with
`submission_status=rpc_returned`, valid pre/post observations, and
`action_label_kind=commanded_not_measured` produce replay. HUMAN feedback works
without policy requests. Sensor-only HIL intents, predictions, overwritten
commands, HOLD, preview, unknown submissions, missing/stale frames, and retired
epochs do not become samples. `rpc_returned` is submission acknowledgment;
native adoption status is retained without claiming every command was applied.

`learning_action` is normalized and checked against `sent_target` using its
`action_reference_pose`, which may be the earlier inference/HIL sampling pose.
Replay reconstructs `sent_target` relative to the actual execution pre-observation,
divides by that event's scale, then rotates into the policy EEF frame. Gripper
commands come from the actual signed label. SpaceMouse's threshold/exponent-mapped
normalized intent is retained separately in `info.hil_action` (six axes, optionally
plus gripper), clipped to `[-1,1]`; it is never divided by the old fixed scale or
substituted for the actual submitted target.
An executed target outside the policy action box is excluded without clipping
it into a different target. `info.replay_observations` carries the correct
execution pre-observation through the actor/demo recorder even when preceding
Gym calls were HOLD heartbeats or unrelated predictions.

Task rewards come from the existing local classifier/Space/Shift logic when
PC2 has no task-outcome hook. PC2's `training_ready=false` due solely to missing
task outcome fields does not invalidate otherwise complete execution feedback.
No replay sample is fabricated for a manual terminal signal on an invalid
heartbeat. The existing single-step SAC objective/discount is retained per
accepted command, with real `dt` and command-duration metadata saved; this is
not a new delay-aware or variable-duration critic.

RTC disables the old two-frame request pairing and always uses explicit next
images. Saved data has `replay_schema=rtc_decision_command_v2`; loading old
one/two-frame demo files, caches, or buffers into RTC training fails explicitly.

POLICY rows follow synchronous HIL-SERL: `(inference observation, sampled
action, next decision observation)`. The adapter caches each request's
observation and sampled action (`info.replay_action`, inside the policy box but
before base-frame rotation and workspace clipping) and pairs it with the
executed command by `request_id`. A row waits for its successor command
(`next_command_id`): a POLICY successor supplies its inference observation as
`next_observations`; a HUMAN/HOLD successor, a lost successor event or a
terminal row uses the next pre-observation (`info.replay_next_observation`
records which). POLICY rows whose inference is no longer cached are excluded as
`missing_decision_observation`. The re-encoded executed command stays in
`info.executed_policy_action` for diagnostics only. HUMAN rows keep their v1
meaning, so v1 rows with `source=HUMAN` (existing demos) still load; v1 POLICY
rows are rejected. `rtc_feedback.decisions` reports how often the wire action
was clipped, missing `tcp_vel`, and the decision-to-send latency.
Each row saves `execution_action_scale` and matching policy/wire scale metadata.
Demo/cache/learner loading validates the stored scale and normalized action box,
without comparing against the fake learner environment's fallback scale.
The scale is retained as metadata rather than adding new model features; data
from different physical scales is not automatically rescaled into a single
physical action space.
Collect fresh RTC demonstrations and use a new checkpoint directory, for example
from the `examples` directory:

```sh
python record_demos.py --exp_name=demo --successes_needed=20
python train_rlpd.py --learner --exp_name=demo --checkpoint_path=learned_gripper_rtc_run --demo_path=demo_data/NEW_RTC_DEMOS.pkl
python train_rlpd.py --actor --exp_name=demo --checkpoint_path=learned_gripper_rtc_run
```

Raw feedback camera selection must match PC2's policy-builder selection.
Defaults match the current local DROID camera IDs. Override before launching
the recorder/actor if PC2 uses different cameras:

```sh
export HIL_SERL_RTC_CAMERA_MAPPING='{"exterior_0":"37322041_left","exterior_1":"37818728_left","wrist":"19006932_left"}'
```

Raw BGRA frames are converted to RGB and resized/padded like DROID's inference
images. A missing or black required camera is an error; no view is guessed.

During local reset, inference returns zero Cartesian deltas plus signed gripper
hold, feedback continues, and reset samples are discarded. Space confirmation
rebases the relative pose and resumes the policy. This does not cancel targets
already scheduled on PC2; use DROID's HIL/Stop authority for physical reset.
Session/recovery/disconnect boundaries cannot connect replay across episodes.

Local contract tests (including the actual DROID client/codec/Worker with a fake
robot) can be run with:

```sh
PYTHONPATH=examples:serl_launcher:tests:/path/to/openpi/packages/openpi-client/src \
DROID_INFRA_ROOT=/path/to/droid-infra python -m pytest tests/test_droid_rtc_env.py -q
```

## Legacy adapter reference

The remainder documents the older request/response adapter. Select it only for
an older DROID client with `HIL_SERL_DROID_RTC=0`; current DROID's RTC evaluation
entrypoints require the RTC adapter above. Legacy gripper wire values are
explicitly declared as `policy_gripper_action_space=position`.

## Control sequence

The policy WebSocket retains one response per request. In a per-step DROID
execution loop, the sequence is:

1. DROID captures `obs_t` and samples the master in the same acquisition
   phase. It fixes the current HIL absolute target and its same-step
   `hil_action`/`hil_action_valid` before pushing the observation.
2. DROID blocks waiting for an action.
3. HIL-SERL converts the observation and runs the current policy.
4. HIL-SERL returns one action with shape `(1, 7)`.
5. DROID uses the frozen HIL target, or combines the returned policy delta
   with the exact original `obs_t` pose. Both submit an absolute EEF target
   through the same NUC path, then sleep for the rest of the 10 Hz period.
6. DROID pushes `obs_t+1`.

On the HIL-SERL side, `reset()` waits for the first request. `step(action_t)`
replies to that request and blocks until the next request. This is a WebSocket
request boundary; DROID owns when a response executes. With consecutive control
observations, the actor and demo recorder write the transition after `obs_t+2`.

The DROID policy client must use `exec_horizon=1`,
`control_hz=10`, `action_space=cartesian_velocity`, and
`hil_drive_master=false` if master following is not wanted. In the updated
DROID `codex/hil-eef` branch, enabling this setting follows measured slave
joints using the original joint-position follow path. Under
`absolute_target_obs_normalized_action_v3`, `cartesian_velocity` remains the policy wire
action type; robot submission uses `cartesian_position` for both policy and
HIL. The current NUC uses native Cartesian impedance control: the absolute
goal enters its latest-target slot and 1 kHz torque loop. Policy evaluation
does not use the legacy Franky differential IK/joint-stream path.

Synchronous or asynchronous inference/execution is configured on DROID at
startup. HIL-SERL does not advertise a forced execution mode or reject async
`control_mode` snapshots. It continues returning one normalized `(1, 7)` EEF
action per request. The current DROID branch defaults to background inference;
its existing `chunk_execution_mode=sync` implements joint-position chunk
convergence and currently excludes Cartesian/HIL evaluation. Selecting a
per-step synchronous EEF loop is a DROID-side capability, independent of this
adapter's delta-pose conversion.

The existing two-frame replay checks remain: skipped control-step observations
are excluded rather than treated as consecutive frames. Accepting an async
request does not add execution acknowledgments or variable-delay replay
alignment; those require the actual executed-action history from DROID.
The native 1 kHz impedance loop is unaffected.

As of 2026-10-11, the default configuration matches
`droid-infra/config/fr3/cartesian_impedance.json`:

- `ACTION_SCALE=0.2`: translation in metres, rotation vector in radians;
- policy and wire scales both `0.2 m / 0.2 rad`;
- `eef_target_limit_mode=bounded`;
- workspace xyz minimum `[-1, -1, -0.1]`, maximum `[1, 1, 1.5]`;
- independent HIL translation/rotation norm limits `0.2 m / 0.2 rad` on PC2.

Keep these values synchronized with NUC preparation metadata. PC2 rescales
the advertised policy box by backend/source scale and labels HIL using the
backend execution scale; a mismatch can invalidate replay even if normalized
responses look correct. `HIL_SERL_EEF_TARGET_LIMIT_MODE` may override the mode
for another backend, but must match that backend. HIL targets outside the
representable policy range are rejected before replying or recording.
When supplied, the observation's `eef_action_scale` and `eef_target_limit_mode`
are checked against the server configuration, including on policy-only steps.

## Wire protocol

The server listens on `ws://0.0.0.0:8000` by default. Override it with:

```bash
export HIL_SERL_POLICY_SERVER_URL=ws://0.0.0.0:8083
```

Immediately after connecting, the server sends a binary MessagePack metadata
frame encoded with the same ndarray representation as
`openpi_client.msgpack_numpy`. It advertises 128×128 images, a one-step
execution horizon, and a `(1, 7)` Cartesian action.

握手 metadata 必须在 MessagePack 解码后可直接进行 JSON 序列化，因为 PC2
会将它写入 rollout 元数据。`policy_to_droid_scale` 使用六元素数值列表；
观测和动作仍使用 NumPy 数组及原有 MessagePack 编码。

Each DROID request must contain:

- `endpoint`: fixed string `"action"`
- `session_id`
- `observation/cartesian_position`: `(6,)`, base-frame xyz + XYZ Euler angles
- `observation/gripper_position`: `(1,)`, DROID convention 0=open, 1=closed
- `observation/force_torque`: `(6,)`, force followed by torque
- `observation/hil_mode_code`: `(1,)`, previous step, 0=policy and 1=HIL
- `eef_control_protocol`: `"absolute_target_obs_normalized_action_v3"` (the
  `observation/`-prefixed alias is also accepted); absent means legacy client
- `observation/action_step`: int64 `(1,)`, nonnegative control-step index in
  the current `session_id`; v3 requires consecutive observations for replay
- `observation/eef_reference_cartesian_position`: float64 `(6,)`, the exact
  same `obs_t` pose used to build the target; model input stays float32
- `observation/hil_target_cartesian_position`: `(6,)`, fixed HIL target in
  base-frame xyz + XYZ Euler, required for valid v3 HIL steps
- `observation/hil_gripper_target`: `(1,)`, actual HIL gripper target, required
  for valid v3 HIL steps; 0=open, 1=closed, current measured value=hold
- `observation/action_will_execute`: bool `(1,)`; v3 preview steps never enter replay
- `observation/gripper_action_enabled`: bool `(1,)`; disabled means hold for
  both submitted commands and replay labels
- `observation/eef_action_scale`: float64 `(6,)`, effective NUC delta scales;
  the unprefixed alias is accepted, and older clients may omit it
- `hil_action` / `observation/hil_action`: new EEF HIL client fields, float32 `(6,)`,
  same-step base-frame target error divided by DROID's `0.2 m / 0.2 rad`
  scale, normalized with the same semantics as policy wire actions and without gripper
- `hil_action_valid` / `observation/hil_action_valid`: bool `(1,)`, same-step
  intervention validity; older clients omit both pairs (missing HIL labels are
  excluded from replay, as described below)
- `observation/tcp_vel`: optional `(6,)`, base-frame `[vx, vy, vz, wx, wy, wz]`
  in m/s and rad/s (alias `state.tcp_vel`); older backends omit this key
- `observation/exterior_image_0_left`: RGB uint8
- `observation/exterior_image_1_left`: RGB uint8
- `observation/wrist_image_left`: RGB uint8

Since 2026-09-15, the updated DROID Franky/PC2 stack also sends
`observation/tcp_vel`: float32 `(6,)`, `[vx, vy, vz, wx, wy, wz]` in the robot
base frame, with units m/s and rad/s. The main evaluation client also sends
the alias `state.tcp_vel`. Older backends omit both keys when no measurement
is available; missing data is not replaced by a zero measurement on the wire.
These are currently additional wire fields, not required inputs of this
repository's adapter; see the integration status below.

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
delta_eef = a_policy * [0.2 m, 0.2 rad]
delta_base.translation = R_base_eef * delta_eef.translation
delta_base.rotation    = R_base_eef * delta_eef.rotation
a_droid = delta_base / [0.2 m, 0.2 rad]
```

The same rotation is applied to linear and angular components. Intervention
transitions use the inverse transform at `s_t`, so their replay action is also
EEF-frame. The action actually sent to DROID remains base-frame as required by
`cartesian_velocity`.

DROID's first six wire values are normalized to `[-1, 1]`. Translation and
rotation are each constrained to unit L2 norm by the adapter and PC2's
`EEFActionContract`. A single-axis action of `1` requests `0.2 m` or `0.2 rad`;
`0.2` requests `0.04 m` or `0.04 rad`. Multi-axis vectors share each norm
budget. These are target deltas, not velocity commands or native trajectory
speed limits; the outer request cadence remains 10 Hz.

The adapter mirrors the NUC workspace clip before replying, then transforms
the final physical delta back to the EEF policy frame for replay. PC2 also
clips workspace before submitting the absolute target. HIL uses independent
physical norm limits from NUC metadata, followed by workspace clipping. With
the current equal `0.2` scales and limits those HIL labels fit the policy box.
The server checks the final HIL target against its label without silently
clipping a larger target into a smaller replay action. Increasing backend HIL
limits beyond the policy range requires a corresponding adapter/data change.

In v3 the rotational delta is a base-frame rotation vector. DROID forms
`R_target = Exp(delta_rotation_base) * R_obs_t`; absolute poses on the NUC wire
still contain XYZ Euler angles. The NUC uses its native quaternion-error
impedance controller. There is no Euler-angle addition or subtraction in the
action-label conversion.

Internally, the learned gripper action remains the HIL-SERL three-way command:
`-1=close`, `0=hold`, `+1=open`. Before the response is sent it is converted to
DROID's absolute gripper target: `close -> 1`, `open -> 0`, and `hold -> the
current measured gripper position`.

## Policy observation

The policy receives three 128×128 RGB images and a 19-dimensional
proprioceptive vector:

- end-effector pose: 6 values;
- end-effector twist: 6 values, now filled from the DROID wire field
  `observation/tcp_vel` (or `state.tcp_vel`) and rotated into the current
  EE frame; older backends that omit both keys receive a zero placeholder;
- force: 3 values;
- torque: 3 values;
- gripper position: 1 value.

The pose is expressed relative to the first end-effector pose of the current
DROID session. Relative translation is expressed in the reset frame and
relative rotation is XYZ Euler, matching the ego-centric intent of HIL-SERL.
Force and torque retain the coordinate frame and tare behavior of the DROID
request.

### Measured TCP velocity: DROID support and adapter status

The native impedance backend computes measured velocity using the Franka
model Jacobian and measured joint velocities. The legacy Franky equivalent is:

```python
state = robot.state
jacobian = robot.model.zero_jacobian(franky.Frame.EndEffector, state)  # (6, 7)
tcp_vel_base = jacobian @ np.asarray(state.dq)
```

The Jacobian and measured joint velocities use the same state snapshot. The
reference point is the configured EE origin used by DROID's existing
`cartesian_position`, including its configured tool transform. The last three
values are physical angular velocity, not Euler-angle derivatives. There is
no action normalization, pose differencing, control-rate scaling, or extra
filtering in this calculation.

The field travels through these paths:

| Layer | Field |
|---|---|
| DROID raw observation / HTTP `robot_state` | `robot_state.tcp_vel` |
| Recorded HDF5 | `observation/robot_state/tcp_vel` |
| Main PC2 policy request | `observation/tcp_vel`, alias `state.tcp_vel` |
| HIL-SERL adapter output | `state.tcp_vel`, rotated into the current EE frame |

**Integration status:** `examples/experiments/demo/droid_env.py::_construct_obs`
reads `observation/tcp_vel` (or `state.tcp_vel`) via `_optional_vector`, rotates
both the linear and angular components with the inverse of the current absolute
EE orientation, and emits the result as `state.tcp_vel`. Older backends that
omit both keys get an explicit local zero fallback. The observation dimension
remains 19; replacing the zero placeholder changes the input distribution seen
by existing checkpoints, so training runs that mix pre/post-fix replay data
should be avoided.

### 固定绝对目标与同帧归一化 HIL 标签（v3，2026-09-23）

新协议名为 `absolute_target_obs_normalized_action_v3`。HIL 与 policy 都向 NUC 提交
从臂 EEF 绝对目标；policy 和 replay 仍使用相对 **原始 obs_t** 的增量。
NUC 本地状态用于求解控制误差，不替换学习动作的参考状态。

#### 两路目标与动作语义

```text
HIL（获取 obs_t 的阶段）：
主臂关节快照 → 原主从关节映射 → 从臂目标关节 q_target
→ 从臂 FK → 原始从臂 EEF 目标
→ 相对 obs_t 求差、施加独立 HIL 范数限幅及 workspace 裁剪 → 固定最终 EEF 目标
→ hil_action_t = 最终目标相对 obs_t 的六维物理差值 / DROID 0.2/0.2

Policy：
obs_t → 模型输出归一化 EEF 系增量
→ HIL-SERL 将平移/旋转向量转到基座系并按 DROID 尺度编码
→ 客户端用同一 obs_t 的精确位姿合成最终 EEF 绝对目标

共同下游：
绝对 EEF 目标 → NUC 读取反馈 B → 计算目标相对 B 的误差
→ native 最新目标槽 → 参考滤波/速度限制 → 1 kHz 笛卡尔阻抗力矩控制
```

从臂 FK 的输入是映射后的**从臂目标关节角**，不是主臂关节角直接套入
从臂模型。需核对从臂 FK 的 TCP 与 Franka 观测的 EEF 定义；本方案不需要
使用主臂 FK 来定义人工 EEF 意图。从臂带动主臂仍使用原关节位置跟随。

服务端 metadata 提供：

- `policy_eef_delta_scale`：六元素 JSON 数值列表，默认
  `[0.2, 0.2, 0.2, 0.2, 0.2, 0.2]`，EEF 系米/弧度；
- `eef_control_protocol`：`absolute_target_obs_normalized_action_v3`；
- `hil_gripper_action_space`：`discrete_open_close_hold`；
- `hil_gripper_deadband`：保留兼容字段，默认 `0.01`；当前客户端以
  主臂映射夹爪值 `>=0.5` 闭合、`<0.5` 张开，禁用夹爪时保持实测值。

当前客户端对原始 HIL 目标相对 `obs_t` 的平移/旋转向量分别施加
NUC 独立物理范数限制（当前均为 `0.2`），随后裁剪 workspace 并固定目标。
未提供独立 HIL 限幅的旧 backend 继续使用共享 policy 范围与组范数限制。
原始 FK 目标与最终提交目标分开记录；`hil_action` 标签只对应后者。
这样不会出现“机械臂收到较大目标，replay 却悄悄裁成较小动作”。

#### 标签字段

```python
# Base frame, normalized DROID action, no gripper.
hil_action = [delta_x/0.2, delta_y/0.2, delta_z/0.2,
              delta_rx/0.2, delta_ry/0.2, delta_rz/0.2]
delta_p = p_target - p_obs_t                                    # metres
delta_r = (R_target * R_obs_t.inv()).as_rotvec()                  # radians
```

`hil_action` / `observation/hil_action` 为 float32 `(6,)`；
`hil_action_valid` / `observation/hil_action_valid` 为 bool `(1,)`。
`hil_action` 是**最终固定目标的归一化 DROID 命令标签**；其对应目标已完成
上述幅度限制。物理差值通过逐项乘 `[0.2]*6` 恢复，不要把它
与限制前的原始 FK 目标误差混为一谈。
旋转是基座系 rotation vector，不能用 Euler 分量相减。

协议另携带同一采样的 `eef_reference_cartesian_position`（float64），
以及 `hil_target_cartesian_position`（xyz + XYZ Euler）和
`hil_gripper_target`。精确参考位姿只供命令语义转换和校验，不增加模型
19 维 proprio 输入。服务端校验该参考位姿与原 float32 观测一致。

Policy 步骤 `hil_action_valid=False`；HIL 有效零动作仍为 `True`，包括
接管初始步。动作表示请求目标，始终不使用 `obs_t+1 - obs_t` 的实际位移。
`hil_gripper_target` 必须能由 policy 的三态夹爪准确表示：

| DROID 目标 | Replay 夹爪动作 |
|---|---|
| 0，且不同于本步观测值 | +1：open |
| 1，且不同于本步观测值 | −1：close |
| 本步观测值 | 0：hold |

当前客户端将主臂映射得到的连续夹爪意图按中点离散化：`>=0.5` 为
闭合目标 `1`，`<0.5` 为张开目标 `0`；禁用夹爪时保持本步实测值。
线上 `hil_gripper_target` 始终为实际提交目标，不根据从臂运动方向反推。

夹爪没有到位、实际还在反方向运动，都不改变这个命令标签。
`gripper_action_enabled=False` 时，两路提交和 replay 都保持 hold。
任意其他连续中间夹爪目标不属于本 policy 的动作空间，v3 会明确拒绝。

#### 同帧采样、提交与 replay 时序

```text
获取 obs_t，并在同一采集阶段读取主臂
→ 固定本步 HIL 目标、hil_action_t、夹爪目标、action_step=t
→ 随 obs_t 一起请求 policy
→ HIL-SERL 保存当前请求的标签，再回复 policy 动作
→ DROID 选择本步已固定的 HIL 目标或由 obs_t 合成的 policy 目标
→ 经共同绝对目标链路提交 NUC，记录并补齐周期
→ 获取 obs_t+1；HIL-SERL 校验 session 与 action_step=t+1
→ env.step() 返回；照常下发 action_t+1
→ 获取 obs_t+2；存入 (obs_t, action_t, 两步回报, obs_t+2)
```

HIL 采样后即使主臂在推理期间继续移动，也不能重算当前步目标；新的
主臂意图在下一控制步采样。主臂与从臂采样处于同一阶段，不代表两套
硬件具有完全相同的采样时间戳。

`hil_action_t` 随 **obs_t** 发送，不需要 NUC 反馈，也不晚移一帧。
`env.step()` 仍在 `obs_t+1` 返回，但训练和演示录制会继续等待下一条
有效请求，才以 `obs_t+2` 作为 `next_observations` 入库。期间正常下发
`action_t+1`，不跳过控制周期。NUC 返回的局部 EEF
误差是另一份控制诊断量，不可拿来替换 `obs_t` 对应的动作标签。
旧 `hil_mode_code` 仍表示前一步，仅用于兼容；v3 是否 HIL 由当前请求
的 `hil_action_valid` 决定。

协议要求 `exec_horizon=1`，每控制步都有一个请求；默认目标更新频率
10 Hz，实际周期仍受推理、通信、日志与硬件状态影响。共享下游链路
并不能保证机械臂每步到达目标；native 最新目标槽也可能被下一目标覆盖。

#### HIL-SERL 校验与入库

`DroidPolicyServerEnv.step()` 在响应之前保存当前请求标签，并验证：

1. 将 `hil_action` 乘 DROID `0.2/0.2` 后，必须与固定目标相对精确
   `obs_t` 的位置差/旋转向量一致；
2. 将恢复后的两组三维物理向量用 `R_obs_t.T` 转到 EEF 系，再除以 policy 六维
   action scale；结果必须在 policy 范围内，并满足 DROID 组范数限制；
3. 只允许浮点舍入级别的边界修正；目标不匹配、不可表示的幅度或夹爪
   目标、缺失必要字段，都在回复前明确报错，禁止通过重裁标签掩盖；
4. 同一 connection/session 下下一请求的 `action_step` 必须恰好加 1。
   重复、跳步、缺少下一步编号或协议切换，当前 transition 标记 invalid；
   断连或 session 切换也不保存没有对应 next_obs 的最后一条 transition；
5. `action_will_execute=False` 表示 preview，`transition_valid=False`，
   `transition_invalid_reason="preview_only"`，不会写入 demo 或 online replay。

合法 HIL 标签转换结果在 `info["intervene_action"]` 中，七维 EEF 系
归一化动作含三态夹爪。原始 `hil_action`、固定目标、夹爪目标和
`action_step` 保留在 info 用于诊断。actor 及 `record_demos.py` 使用
该命令动作入库；字段不追加到神经网络 observation 中。

两帧 replay 使用 `reward_t + γ reward_t+1`，非终止 bootstrap 系数为
`γ²`；图像也显式保存 `obs_t+2`，不能再用相邻 replay 记录推断下一帧。
一帧旧数据不与两帧数据混合，加载旧演示或 replay 文件会报错。
每条新 transition 的 `infos` 还记录 `policy_eef_delta_scale` 和
`droid_eef_delta_scale`。RLPD 加载示范、在线 buffer、干预 buffer 及
录制器恢复缓存时校验 policy 尺度；缺少标记或仍为旧 `0.01/0.06`
的数据会被拒绝。请重新采集示范并使用新的 checkpoint 目录，避免
旧策略权重与新执行幅度混用；现有权重文件本身不包含可校验的尺度标记。
当前配对保留 `obs_t` 的 HIL/policy 命令标签，但 `obs_t+2` 也受到
`action_t+1` 影响；因此它是延迟归因的训练约定，并非证明单个动作
独立决定两帧后的状态。断连、跳步、无效请求及 episode 边界会丢弃
无法凑齐两帧的尾部样本。

旧的 `HIL_ALIGN_ACTION_DELAY` 一拍动作平移实验已删除，自主动作不再二次平移。
人工动作不施加旧 1.6 增益；`HIL_INTERVENTION_ACTION_GAIN` 不再读取。

#### 旧客户端兼容

没有 `eef_control_protocol` 的旧客户端保持既有行为：同帧 `hil_action`
经旧 DROID 限幅及 policy 范围裁剪后转换；夹爪仍由前后实测差值估计。
缺少整对 HIL 标签时，旧模式码判为人工覆盖的 transition 会以
`missing_hil_action` 跳过，不会退回用实测 EEF 位移伪造标签。
这些旧语义不具备 v3 的目标一致性保证，应与 v3 数据分开采集和训练。
连接旧 Franky backend 时必须显式恢复其 `0.075/0.15` 协议尺度，
不能沿用当前 native impedance 的 `0.2/0.2` 默认值。

完整客户端和 NUC 实现见相邻仓库
[笛卡尔阻抗控制文档](../../droid-infra/docs/cartesian_impedance_control.md) 和
[评估策略接口](../../droid-infra/docs/evaluation_policy_api.md)。

## Markov alignment and 10 Hz deadline

The environment never performs an extra observation read: `step(a_t)` returns
when the next client request supplies `s_{t+1}`. The actor and demo recorder
keep that same-frame action label and wait for the following request before
storing `(s_t, a_t, s_{t+2})`. The client still sends `a_{t+1}` on schedule,
so the second observation can reflect both commands. Missing or invalid
requests prevent the incomplete two-frame tuple from being stored.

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

键盘输入沿用旧版 `reward` / `mark` 字段的处理语义。按键在运行
HIL-SERL 采集脚本或 actor 的电脑上监听（使用 `pynput`，需要可用的桌面
键盘监听环境；learner 的 fake environment 不启动监听）：

- **空格**：相当于 `reward=1`，当前 episode 成功结束，终止奖励为 1。
- **左或右 Shift**：相当于 `mark=1`，当前 episode 强制失败。
  同一步同时收到空格和 Shift 时，强制失败优先。
- **本地步数上限**：episode 达到 `MAX_EPISODE_LENGTH`（demo 任务 150 步）后
  以 failure 终止，等价旧 Franka 设置下的超时终止。该终止由
  `DroidLocalHorizonWrapper` 在 `KeyboardSignalWrapper` 之上强制执行；复位
  期间 DROID 会话继续收到零动作，会话本身不受影响。
- **复位确认**：episode 结束后，人工将机械臂和物体复位，再重新按下并
  释放空格开始下一轮。结束本轮时按住的空格不会同时确认复位，确认复位
  的空格也不会被计作下一轮成功。

视觉分类器仍在 HIL-SERL 运行，成功概率超过 0.8 时也会成功结束 episode，
与空格成功信号为或关系；Shift 强制失败优先于分类器。

演示录制只保存成功轨迹，失败轨迹丢弃。真实训练仍逐步写入全部有效
transition，包括失败轨迹；人工干预步骤还会写入 intervention buffer。
`record_success_fail.py` 分类器数据采集沿用逐帧标签：按住空格连续采集
当前成功帧，松开后其他有效帧为负样本。此模式的空格不结束 episode、
不触发复位；Shift/f 仍可结束本轮并进入复位确认。SSH stdin 后端通过
终端发送的空格重复字节标记成功帧。训练和 `record_demos.py` 仍使用
空格结束成功 episode 的原有语义。
RTC 分类器采集只使用已验证的当前相机观测，不组装动作 replay，也不要求
`learning_action` 能还原 `sent_target`。动作标签校验继续适用于训练和演示
录制。普通运行异常与 Ctrl-C 一样，退出前会补存尚未落盘的分类器样本；
普通异常仍保留原始 traceback。
RTC 在两条执行反馈之间可能只返回当前观测（`awaiting_executed_command`）。
此时空格仍会将当前观测保存为分类器正样本，并显示 `[成功样本]`；这只适用
于图像分类器数据，不会将该观测作为有效动作 transition 写入策略 replay。
每轮结束会打印 `reason`、`reward`、`mark` 和 `transition_valid`，便于区分
人工标记与 DROID session 边界触发的复位。

仅在 `record_success_fail.py` 奖励分类器数据采集中，按 **1** 暂停保存正/负
样本，按 **2** 恢复采集。暂停期间仍更新观测、保持 DROID 通信，
Shift 结束及空格复位确认照常生效；恢复后从新的控制步开始保存样本。暂停中的
空格成功帧会被丢弃（进度条会告警且不计数），需恢复后重新标记。样本在每个
episode 边界（人工复位窗口）增量落盘到 `classifier_data/` 的分片文件，
Ctrl-C 中断退出时也会补存内存中未落盘的帧；训练脚本按文件名通配符批量
加载全部分片。采集 env 不启用本地步数截断，episode 长度完全由人工控制。

按键结束 episode 不会关闭 DROID 连接。等待复位确认时，HIL-SERL 持续回复
零位移、夹爪保持动作，使 DROID 的 HIL 人工控制仍可用于复位；这些复位
步骤不录入数据。确认后以最新 observation 重设相对位姿原点，同一 DROID
session 内可以开始下一个 HIL-SERL episode。

A WebSocket connection change or a new `session_id` also ends the HIL-SERL
episode. The final command of a disconnected session has no
`next_observation`, so it is deliberately not inserted into replay. A new
client observation is required before control can resume.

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

Use Space/Shift to end each HIL-SERL episode, then Space to confirm reset.
DROID may retain its connection/session across these episodes.

The classifier collection and training scripts use their working directory
for `classifier_data/` and `classifier_ckpt/`. Run them from `examples/` so
the checkpoint lands at the location used by the demo configuration:

```bash
cd examples

# 1. Collect frame labels: Space=positive, other frames=negative.
#    Shift=force failure; after reset, press/release Space to continue.
PYTHONPATH=.:../serl_launcher python record_success_fail.py \
  --exp_name=demo --successes_needed=200

# 2. Train the three-camera reward classifier.
PYTHONPATH=.:../serl_launcher python train_reward_classifier.py \
  --exp_name=demo

# 3. Optional online classifier validation. It sends only zero Cartesian
#    commands and holds the current gripper while DROID advances frames.
PYTHONPATH=.:../serl_launcher python test_reward_classifier.py \
  --exp_name=demo --threshold=0.8

# 4. Record HIL demonstrations: classifier OR Space succeeds; Shift discards.
#    Use --nouse_classifier before a classifier checkpoint is available.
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
`--eval_checkpoint_step`. Use the same success/failure keys and Space reset
confirmation for each evaluation episode:

```bash
PYTHONPATH=examples:serl_launcher python examples/train_rlpd.py \
  --actor --exp_name=demo \
  --checkpoint_path=/path/to/new_run \
  --eval_checkpoint_step=<checkpoint-step> --eval_n_trajs=20
```

Old joint-state/two-camera checkpoints and pickle buffers are intentionally
incompatible with this observation/action schema.

## DROID 7-D response compatibility

The current desktop `droid-infra` working tree accepts this server's `(1, 7)`
Cartesian response. Its action-space-aware validator and preparation path use
the final element as the gripper target. No padding value is needed;
joint action spaces retain their 8-D layout.
