# DROID × HIL-SERL integration

`examples/experiments/demo` now runs as a DROID-compatible policy server. DROID
owns the robot, cameras, HIL controller, action submission, and 10 Hz timing;
HIL-SERL owns inference, reward inference, replay buffers, and learning.

## Control sequence

The control path is strictly serialized:

1. DROID captures `obs_t` and attaches same-step `hil_action` /
   `hil_action_valid` before sending the policy request.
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
`hil_drive_master=false` if master following is not wanted. In the updated
DROID `codex/hil-eef` branch, enabling this setting follows measured slave
joints; HIL intervention uses the same Cartesian increment path as policy.
See the new HIL observation contract and current adapter status below.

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
- `hil_action` / `observation/hil_action`: new EEF HIL client fields, float32 `(6,)`,
  same-step base-frame target error in m/rad, unnormalized and without gripper
- `hil_action_valid` / `observation/hil_action_valid`: bool `(1,)`, same-step
  intervention validity; older clients omit both pairs (missing HIL labels are
  excluded from replay, as described below)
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
EEF policy action corresponding to the command actually sent after any DROID
group-norm limiting. Human labels additionally clip to the learned `[-1,1]`
action range; larger human commands therefore have saturated replay labels.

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

### HIL 动作标签 `hil_action`（DROID 侧新增，2026-09-17）

DROID `codex/hil-eef` 分支的 Evaluation 已在推理前计算本步人工动作，
将其加入本帧 observation，并让随后执行复用同一次计算结果。本节描述
DROID 侧已实现的协议；HIL-SERL 适配器现已用该字段生成干预动作标签。
DROID 的 EEF HIL 启用仍需要真实主臂 URDF、关节零位及坐标系标定配置。

#### 字段、单位和存储路径

| 层级 / 字段 | 类型 / shape | 语义 |
|---|---|---|
| Evaluation 原始 `obs["hil_action"]` | float64 `(6,)` | 本步从臂目标 EEF 与本步从臂观测 EEF 的差值 |
| 请求 `hil_action`、`observation/hil_action` | float32 `(6,)`，两者为别名 | 同一份六维物理量 |
| 原始 `obs["hil_action_valid"]` | bool 标量 | 本步是否人工接管、差值是否有效 |
| 请求 `hil_action_valid`、`observation/hil_action_valid` | bool `(1,)`，两者为别名 | 同帧有效标记 |
| H5 `observation/hil_action` | 每控制步六维 | 与该行 observation 对应的 HIL 差值 |
| H5 `observation/hil_action_valid` | 每控制步 0 / 1 | 有效性掩码 |

动作排列及公式：

```python
# 从臂基座坐标系；未归一化、未限幅；不含夹爪。
hil_action = [delta_x, delta_y, delta_z, delta_rx, delta_ry, delta_rz]

delta_p = p_target - p_obs                          # m
# R_obs 由本帧 observation/cartesian_position[3:6] 的 XYZ Euler 构造。
delta_theta = Rotation.from_matrix(R_target @ R_obs.T).as_rotvec()  # rad
```

- 前三维是目标位置减去本帧实测位置，单位米。
- 后三维是基座系旋转向量，单位弧度，不能用 Euler 角逐项相减代替。
- 这是请求执行的目标差值；不表示 `obs_t+1 - obs_t` 的实际完成位移。
- `hil_action` 不包含夹爪，也不是 DROID 的七维归一化 wire action。
  DROID 真正提交的动作另存于 H5 `action/command_action`：
  `[6D normalized EEF, gripper_position]`，夹爪为 `[0,1]` 绝对目标，0=开、1=闭。
- policy 模式或关闭 HIL 时：六维零向量，`hil_action_valid=False`。
  刚进入 HIL 时会重抓主从臂 EEF 原点，因此差值可为零，但 valid 为 True。
- 主臂停住、从臂尚未到目标时，差值仍随本帧从臂反馈更新，保留未完成的目标残差。

请求示例：

```python
{
    "hil_action": np.array([0.01, -0.002, 0.0, 0.0, 0.03, 0.0], dtype=np.float32),
    "observation/hil_action": ...,       # 同一数组的别名
    "hil_action_valid": np.array([True], dtype=np.bool_),
    "observation/hil_action_valid": ..., # 同一标记的别名
}
```

#### 同帧时序与 10 Hz

```text
获取 obs_t
→ 读取本步 HIL 状态，必要时重抓原点
→ 主臂 FK / EEF 映射 → 从臂目标 EEF
→ 用 obs_t 的 EEF 求差，写入 obs_t.hil_action / hil_action_valid
→ 发送 obs_t 给 HIL-SERL，等待 policy 响应
→ 若本步为 HIL，复用已计算的人工动作，经统一预处理后提交 NUC
→ 记录本步 observation 和 action，补齐周期
→ 获取 obs_t+1
```

Web 默认 `control_hz=10`，约每 100 ms 更新一次提交给 NUC 的目标；
实际周期受推理、通信和日志耗时影响。Franka 底层持续执行运动，目标提交
不等于已到位。`exec_horizon=1` 时每步请求携带本步标签；若配置多步
chunk，仍只在实际发出推理请求时发送当帧 observation，H5 则每步记录。

**时序区别：** 请求 `obs_t` 中的 `hil_action` 和 `hil_action_valid` 属于
第 t 步；保留兼容的 `observation/hil_mode_code` 仍属于第 t−1 步。
构造 `(s_t, a_t, s_t+1)` 时，需要保留 **current request / obs_t** 的
HIL 标签，等到 `obs_t+1` 到达后使用；不能取 next request 的
`hil_action` 填入上一条 transition。

#### HIL-SERL 适配行为

`examples/experiments/demo/droid_env.py::step()` 在响应当前请求之前读取并
保存 **obs_t** 的 `hil_action` / `hil_action_valid`；收到 `obs_t+1` 后，
用保存的标签构造该 transition 的 `info["intervene_action"]`，不再用
机械臂观测位姿差反推人工动作。支持带 `observation/` 前缀和无前缀的别名，
优先读取带前缀字段；字段必须成对提供，维度错误、非有限值或非 0/1 有效
标记会在回复动作前报错。

1. `hil_action_valid=True` 表示当前步人工介入，包括有效的全零动作；
   `False` 表示策略控制。两者都不依赖下一帧的 HIL 标签或旧模式码。
2. 原始六维物理差值保留在 `info["hil_action"]` 中用于诊断。转换时先
   除以 DROID 尺度（默认 `[0.075 m]*3 + [0.15 rad]*3`），逐分量 clip
   到 `[-1,1]`，再分别对平移/旋转三维向量做单位范数限幅，最后乘回
   DROID 尺度，匹配 DROID 预处理和 IK 限幅的顺序。
3. 使用 **obs_t** 的绝对 EEF 姿态，以 `R_base_eef.T` 将两个三维向量
   转到 EEF 系，再除以 HIL-SERL action scale（默认平移 0.01 m、旋转
   0.06 rad），最终逐分量 clip 到模型的 `[-1,1]` 范围。人工指令超出
   模型范围时，replay 标签会饱和，不能据此精确恢复较大的原始命令。
   旋转标签直接按 rotation vector 处理，不转为 Euler delta。
4. 六维字段不提供夹爪目标，**仅夹爪保留原观测差分策略**：DROID 夹爪
   位置增加超过 deadband 为 `-1=close`，减小为 `+1=open`，其余为
   `0=hold`。这仍是夹爪实测变化的估计，不是同步人工夹爪目标。
5. 字段仅用于动作标签和诊断，不追加到 19 维 proprio 输入。

旧客户端完全不提供这对字段时，`info["hil_action_valid"]=None`，且不
生成 `info["hil_action"]`，与有效零动作和策略模式的 `False` 明确区分。
此时仅用 next request 的旧 `hil_mode_code` 判断上一动作是否被人工覆盖：
策略步骤正常入库；人工步骤返回 `transition_valid=False` 和
`transition_invalid_reason="missing_hil_action"`，由现有 actor/采集脚本
跳过入库，通信及 episode 继续。不会回退到位姿差，也不会将被覆盖的策略
动作误存为人工动作。采集人工演示或干预数据需使用提供新字段的 DROID。

DROID H5 metadata 用
`observation_hil_action_semantics=same_step_target_minus_observed_eef_unscaled_base_m_rad_v1`
标记该观测协议。完整 DROID 实现说明见相邻仓库
[Evaluation EEF HIL 文档](../../droid-infra/docs/evaluation_hil_eef.md)。

**Replay routing:**

`observation/hil_mode_code` is control metadata rather than a neural-network
input and remains previous-step metadata. A valid same-step `hil_action` from
`obs_t` produces `intervene_action` for `(s_t, a_t, s_t+1)`. The actor uses this
action in both the online and intervention replay buffers. Session boundaries
without a next observation still invalidate the transition even if a HIL label
was available.

`train_rlpd.py` 的 actor 与 learner 已移除人工动作幅度补偿，在线干预和
离线 demo 均不再乘以 1.6；旧 `HIL_INTERVENTION_ACTION_GAIN` 环境变量
不再读取。`record_demos.py` 同样保存由当前帧 `hil_action` 转换得到的
`intervene_action`（七维、EEF 系归一化动作，含夹爪），原始六维
`hil_action` 保留在 transition 的 `infos` 中，不用位姿差重建机械臂动作。
有效零动作照常录制，缺少人工标签的 transition 跳过。

actor 默认 `HIL_ALIGN_ACTION_DELAY=0`，使策略与人工命令都按
`(obs_t, action_t, obs_t+1)` 入库；旧版只平移自主动作的实验可显式设为 1。
启动新训练前应清除旧启动环境中的时序平移覆盖值，或显式设为 0。
旧位姿差标签、已放大的 replay 与新命令标签语义不同，不应直接混合训练；
新任务应重新采集 demo 并使用新的 replay/checkpoint 目录。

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
