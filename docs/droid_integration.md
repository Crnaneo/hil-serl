# DROID × HIL-SERL integration

`examples/experiments/demo` now runs as a DROID-compatible policy server. DROID
owns the robot, cameras, HIL controller, action submission, and 10 Hz timing;
HIL-SERL owns inference, reward inference, replay buffers, and learning.

## Control sequence

The control path is strictly serialized:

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
replies to that request and blocks until `obs_t+1`, preserving the Gym
step boundary. The actor and demo recorder write the transition after
`obs_t+2` arrives; DROID continues sending an action on every observation.

The DROID policy client must use `exec_horizon=1`,
`control_hz=10`, `action_space=cartesian_velocity`, and
`hil_drive_master=false` if master following is not wanted. In the updated
DROID `codex/hil-eef` branch, enabling this setting follows measured slave
joints using the original joint-position follow path. Under
`absolute_target_obs_normalized_action_v3`, `cartesian_velocity` remains the policy wire
action type; robot submission uses `cartesian_position` for both policy and
HIL. The NUC computes one differential IK update from its local feedback.
This is not a persistent absolute-EEF servo. See the protocol below.

The server advertises `eef_target_limit_mode=unbounded` by default, matching
the current DROID NUC default (`DROID_EEF_UNLIMITED_TARGETS=1`). Set
`HIL_SERL_EEF_TARGET_LIMIT_MODE=bounded` only when the NUC is configured for
bounded targets too. This mode does not enlarge the HIL-SERL policy action
box: its existing scale is 1 cm / 0.06 rad per axis. A human target outside
that representable range is rejected before being recorded rather than
silently clipped into a false training label.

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
- `hil_action` / `observation/hil_action`: new EEF HIL client fields, float32 `(6,)`,
  same-step base-frame target error divided by DROID's `0.075 m / 0.15 rad`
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
group-norm limiting. For v3 HIL, DROID limits the target to this same
representable policy range before freezing and sending it. The server verifies
that the target and label agree; it does not silently clip a larger executed
target into a smaller replay action.

In v3 the rotational delta is a base-frame rotation vector. DROID forms
`R_target = Exp(delta_rotation_base) * R_obs_t`; absolute poses on the NUC wire
still contain XYZ Euler angles. The NUC uses
`Log(R_target * R_nuc.T)` as the angular error for IK. There is no Euler-angle
addition or subtraction in the action-label conversion.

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

The DROID NUC server now computes measured velocity using Franky's official
Franka model, matching upstream HIL-SERL's base-environment calculation:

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
→ 相对 obs_t 求差、限制到 policy 可表示范围 → 固定最终 EEF 目标
→ hil_action_t = 最终目标相对 obs_t 的六维物理差值 / DROID 0.075/0.15

Policy：
obs_t → 模型输出归一化 EEF 系增量
→ HIL-SERL 将平移/旋转向量转到基座系并按 DROID 尺度编码
→ 客户端用同一 obs_t 的精确位姿合成最终 EEF 绝对目标

共同下游：
绝对 EEF 目标 → NUC 读取反馈 B → 计算目标相对 B 的误差
→ 共同限幅/差分 IK → q_B + Δq → 同一关节目标 worker → Franka
```

从臂 FK 的输入是映射后的**从臂目标关节角**，不是主臂关节角直接套入
从臂模型。需核对从臂 FK 的 TCP 与 Franka 观测的 EEF 定义；本方案不需要
使用主臂 FK 来定义人工 EEF 意图。从臂带动主臂仍使用原关节位置跟随。

服务端 metadata 提供：

- `policy_eef_delta_scale`：六元素 JSON 数值列表，默认
  `[0.01, 0.01, 0.01, 0.06, 0.06, 0.06]`，EEF 系米/弧度；
- `eef_control_protocol`：`absolute_target_obs_normalized_action_v3`；
- `hil_gripper_action_space`：`discrete_open_close_hold`；
- `hil_gripper_deadband`：默认 `0.01`，用于客户端在固定目标前将
  人工夹爪意图转换为 open/close/hold。

客户端先将原始 HIL 目标相对 `obs_t` 的差值转到 EEF 系，按 policy
六维范围限制，再施加 DROID 平移/旋转组范数限制，重建并固定最终目标。
原始 FK 目标与最终提交目标分开记录；`hil_action` 标签只对应后者。
这样不会出现“机械臂收到较大目标，replay 却悄悄裁成较小动作”。

#### 标签字段

```python
# Base frame, normalized DROID action, no gripper.
hil_action = [delta_x/0.075, delta_y/0.075, delta_z/0.075,
              delta_rx/0.15, delta_ry/0.15, delta_rz/0.15]
delta_p = p_target - p_obs_t                                    # metres
delta_r = (R_target * R_obs_t.inv()).as_rotvec()                  # radians
```

`hil_action` / `observation/hil_action` 为 float32 `(6,)`；
`hil_action_valid` / `observation/hil_action_valid` 为 bool `(1,)`。
`hil_action` 是**最终固定目标的归一化 DROID 命令标签**；其对应目标已完成
上述幅度限制。物理差值通过逐项乘 `[0.075]*3 + [0.15]*3` 恢复，不要把它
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

客户端根据主臂映射得到的连续夹爪意图相对上次明确意图的变化，超过
deadband 时选择 open/close 端点，并锁存 0/1 目标，直到主臂给出新的
反向意图。每次进入 HIL 重置锁存；尚无明确变化时保持本步观测值。
主臂夹爪停住后，不会因为从臂反馈越过原连续中间目标而自动反向，避免
在 open/close 之间振荡。线上 `hil_gripper_target` 始终为实际提交目标。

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
并不能保证硬件每步都执行完整，也不能消除 NUC worker 队列等待。

#### HIL-SERL 校验与入库

`DroidPolicyServerEnv.step()` 在响应之前保存当前请求标签，并验证：

1. 将 `hil_action` 乘 DROID `0.075/0.15` 后，必须与固定目标相对精确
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
当前配对保留 `obs_t` 的 HIL/policy 命令标签，但 `obs_t+2` 也受到
`action_t+1` 影响；因此它是延迟归因的训练约定，并非证明单个动作
独立决定两帧后的状态。断连、跳步、无效请求及 episode 边界会丢弃
无法凑齐两帧的尾部样本。

`HIL_ALIGN_ACTION_DELAY=1` 与 v3 明确不兼容：适配器识别新协议时拒绝，
actor 也有启动检查。必须使用默认的 `0`，禁止再次平移自主动作。
人工动作不施加旧 1.6 增益；`HIL_INTERVENTION_ACTION_GAIN` 不再读取。

#### 旧客户端兼容

没有 `eef_control_protocol` 的旧客户端保持既有行为：同帧 `hil_action`
经旧 DROID 限幅及 policy 范围裁剪后转换；夹爪仍由前后实测差值估计。
缺少整对 HIL 标签时，旧模式码判为人工覆盖的 transition 会以
`missing_hil_action` 跳过，不会退回用实测 EEF 位移伪造标签。
这些旧语义不具备 v3 的目标一致性保证，应与 v3 数据分开采集和训练。

完整客户端和 NUC 实现见相邻仓库
[Evaluation EEF HIL v3 文档](../../droid-infra/docs/evaluation_hil_eef.md)。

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
分类器数据采集沿用逐帧标签：空格触发的当前帧为正样本，其他有效帧为
负样本，不再在 session 结束后输入标签或批量标注尾部帧。

仅在 `record_success_fail.py` 奖励分类器数据采集中，按 **1** 暂停保存正/负
样本，按 **2** 恢复采集。暂停期间仍更新观测、保持 DROID 通信，空格成功、
Shift 失败及空格复位照常生效；恢复后从新的控制步开始保存样本。暂停中的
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
