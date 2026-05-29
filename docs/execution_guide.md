# HIL-SERL 执行逻辑与系统架构说明

## 一、系统总体架构

HIL-SERL 是一个"人在环（Human-in-the-Loop）"的机器人强化学习框架，整体由 **三台物理机** 和 **三大软件模块** 构成。

```
┌─────────────────────────────────────────────────────────────┐
│                       HIL-SERL 系统                          │
│                                                             │
│  ┌──────────────┐   agentlace网络    ┌──────────────────┐  │
│  │  Actor 节点   │ ─────数据────────▶ │   Learner 节点   │  │
│  │ (学习用机)    │ ◀────策略参数───── │  (训练用机/GPU)  │  │
│  └──────┬───────┘                   └──────────────────┘  │
│         │ HTTP REST API                                     │
│  ┌──────▼───────┐                                          │
│  │ 机器人服务器  │  ←── ROS/franka_ros 控制 Franka 机械臂   │
│  │ (实时控制PC)  │                                          │
│  └──────────────┘                                          │
│                                                             │
│  SpaceMouse ──▶ Actor 节点  (人类干预输入设备)               │
│  RealSense  ──▶ Actor 节点  (视觉观测相机)                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 二、需要的硬件设备

| 设备 | 数量 | 用途 |
|------|------|------|
| **Franka Panda 机械臂** | 1台（单臂）或 2台（双臂） | 执行动作 |
| **实时控制 PC（RT PC）** | 1台 | 运行 franka_ros + 阻抗控制器，通过 ROS 与机械臂通信 |
| **学习用 PC（Actor PC）** | 1台 | 运行 Actor 节点、读取相机/SpaceMouse、发送指令到机械臂服务器 |
| **训练用 PC（Learner PC）** | 1台（含 GPU） | 运行 Learner 节点，做 SAC 网络训练 |
| **Intel RealSense 相机** | 1-2 台 | 提供腕部 RGB 图像观测（128×128）|
| **3DConnexion SpaceMouse** | 1 台 | 提供 6-DOF 人类干预动作输入 |

> **注意**：Actor PC 和 Learner PC 可以是同一台机器（通过 `--ip localhost`），但正式实验通常分开部署。

---

## 三、启动入口与启动方式

### 前置步骤

**步骤 1 - 在实时控制 PC 上启动机器人服务器**
```bash
# 在实时控制 PC 上（需要 ROS 环境）
cd serl_robot_infra/robot_servers/
python franka_server.py \
    --robot_ip=172.16.0.2 \
    --gripper_type=Franka \
    --flask_url=127.0.0.1
```
该服务启动后监听 HTTP 端口 5000，提供 `/pose`、`/getstate`、`/open_gripper`、`/close_gripper` 等接口。

**步骤 2 - 训练分类器（可选，若使用奖励分类器）**
```bash
# 录制成功/失败样本
python examples/record_success_fail.py --exp_name=ram_insertion

# 训练奖励分类器
python examples/train_reward_classifier.py --exp_name=ram_insertion
# 训练完成后将检查点保存到 classifier_ckpt/
```

**步骤 3 - 录制人类示范数据**
```bash
# 通过 SpaceMouse 手动操作机器人录制演示轨迹
python examples/record_demos.py \
    --exp_name=ram_insertion \
    --successes_needed=20
# 输出: demo_data.pkl（包含 transition 列表）
```

---

### 正式训练启动（以 ram_insertion 实验为例）

**终端 1 — 启动 Learner（训练机，含 GPU）**
```bash
cd examples/experiments/ram_insertion/
bash run_learner.sh \
    --demo_path=../../demo_data.pkl
```

等价于：
```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.3
python ../../train_rlpd.py \
    --exp_name=ram_insertion \
    --checkpoint_path=first_run \
    --demo_path=../../demo_data.pkl \
    --learner
```

**终端 2 — 启动 Actor（学习机，含相机和 SpaceMouse）**
```bash
cd examples/experiments/ram_insertion/
bash run_actor.sh
```

等价于：
```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.1
python ../../train_rlpd.py \
    --exp_name=ram_insertion \
    --checkpoint_path=first_run \
    --ip=<Learner PC 的 IP 地址> \
    --actor
```

---

### 评估已训练策略
```bash
python ../../train_rlpd.py \
    --exp_name=ram_insertion \
    --checkpoint_path=first_run \
    --eval_checkpoint_step=50000 \
    --eval_n_trajs=20 \
    --actor
```

---

## 四、三大核心模块详解

### 4.1 Actor（执行器）

**代码位置**：`examples/train_rlpd.py` → `actor()` 函数（第 92 行起）

**职责**：
- 与真实 Franka 机器人环境交互
- 将观测输入策略网络采样动作（或接受人类通过 SpaceMouse 的干预）
- 将 transition 写入两个缓冲区
- 通过 `agentlace.TrainerClient` 将数据发往学习器

**关键代码段**：
```python
def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    client = TrainerClient("actor_env", FLAGS.ip, ...)

    for step in range(config.max_steps):
        actions = agent.sample_actions(observations=obs, ...)  # 策略采样

        next_obs, reward, done, truncated, info = env.step(actions)

        if "intervene_action" in info:          # 人类干预发生
            actions = info.pop("intervene_action")  # 用人类动作替换
        
        data_store.insert(transition)           # ← 写入在线缓冲区
        if already_intervened:
            intvn_data_store.insert(transition) # ← 写入干预缓冲区
```

---

### 4.2 Learner（学习器）

**代码位置**：`examples/train_rlpd.py` → `learner()` 函数（第 290 行起）

**职责**：
- 启动 `agentlace.TrainerServer` 在后台线程接收 Actor 数据
- 预加载人类示范数据到 `demo_buffer`
- 执行 RLPD 训练：50% 在线数据 + 50% 示范数据，高 UTD（Update-to-Data）的 SAC 训练
- 定期将新策略参数推送回 Actor

**核心 SAC 算法**：`serl_launcher/serl_launcher/agents/continuous/sac.py` → `SACAgent` 类

**关键代码段**：
```python
def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
    server = TrainerServer(make_trainer_config(), ...)
    server.register_data_store("actor_env", replay_buffer)      # 接收在线数据
    server.register_data_store("actor_env_intvn", demo_buffer)  # 接收干预数据
    server.start(threaded=True)

    # RLPD 50/50 采样
    replay_iterator = replay_buffer.get_iterator(batch_size=config.batch_size // 2)
    demo_iterator   = demo_buffer.get_iterator(batch_size=config.batch_size // 2)

    for step in range(config.max_steps):
        for _ in range(config.cta_ratio - 1):         # n-1 次纯 Critic 更新
            batch = concat_batches(next(replay_iterator), next(demo_iterator))
            agent, _ = agent.update(batch, networks_to_update={"critic"})

        batch = concat_batches(next(replay_iterator), next(demo_iterator))
        agent, _ = agent.update(batch, networks_to_update={"critic","actor","temperature"})

        if step % config.steps_per_update == 0:
            server.publish_network(agent.state.params)  # 推送新策略到 Actor
```

---

### 4.3 回放缓冲区（Replay Buffer）

HIL-SERL 维护 **两个独立缓冲区**：

#### 在线缓冲区（replay_buffer / actor_env）

| 属性 | 说明 |
|------|------|
| **代码** | `serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py` |
| **数据结构** | `MemoryEfficientReplayBufferDataStore` |
| **存储内容** | Actor 运行期间所有 transition（包括智能体自主动作 + 人类干预动作） |
| **写入位置** | `actor()` 函数中 `data_store.insert(transition)` |
| **读取位置** | Learner 中 `replay_iterator = replay_buffer.get_iterator(...)` |
| **容量** | 默认 200,000 条 transition |

#### 干预缓冲区（demo_buffer / actor_env_intvn）

| 属性 | 说明 |
|------|------|
| **代码** | `serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py`（同类） |
| **数据结构** | `MemoryEfficientReplayBufferDataStore` |
| **存储内容** | ① 训练前从文件加载的人类示范数据；② Actor 运行中被干预的 transition |
| **写入位置（预加载）** | `main()` 函数中 `demo_buffer.insert(transition)` 从 pkl 文件加载 |
| **写入位置（实时）** | `actor()` 函数中 `intvn_data_store.insert(transition)`（仅干预步） |
| **读取位置** | Learner 中 `demo_iterator = demo_buffer.get_iterator(...)` |

#### 内存优化策略

文件 `memory_efficient_replay_buffer.py` 通过只存每帧单张图像（而非帧堆叠后的所有副本）节省约 50% 内存。采样时通过 `numpy.lib.stride_tricks` 按需展开帧堆叠。

---

## 五、完整数据流图

```
                     【训练前】
  pkl 示范文件 ──────────────────────────────▶ demo_buffer (干预缓冲区)
                                                      │
                     【训练中】                        │
                                                      │
  SpaceMouse ──▶ SpacemouseIntervention wrapper       │
                         │ intervene_action           │
  Franka 机械臂 ◀─── FrankaEnv.step()                 │
         │ obs/reward/done                            │
         ▼                                            │
     Actor 节点                                       │
         │                                            │
         ├──▶ data_store.insert(transition) ──────▶ replay_buffer (在线缓冲区)
         │                                                 │
         └──▶ intvn_data_store.insert(transition) ──▶ demo_buffer (干预缓冲区)
                  (仅干预步)                               │
                                                          │
                     【Learner 侧】                        │
                                                          │
  replay_buffer ─── 50% ──▶ concat_batch ──▶ SAC.update() ──▶ 新策略参数
  demo_buffer   ─── 50% ──▶              │
                                         └──▶ TrainerServer.publish_network()
                                                          │
                                    ◀──────── agentlace ──┘
                                    Actor 接收新策略参数
```

---

## 六、Actor 与 Learner 的交互机制

交互通过 **`agentlace`** 库实现，其核心是 `TrainerServer`（学习器侧）和 `TrainerClient`（Actor 侧）的网络通信。

| 方向 | 内容 | 机制 |
|------|------|------|
| Actor → Learner | transition 数据（obs, action, reward...） | `QueuedDataStore` 自动发送，后台线程写入 Learner 的 `replay_buffer` / `demo_buffer` |
| Learner → Actor | SAC 策略网络参数 | `server.publish_network(agent.state.params)` 广播，Actor 的 `update_params` 回调接收 |
| Actor → Learner | 统计信息（成功率、干预次数等） | `client.request("send-stats", stats)` 点对点发送，记录到 WandB |

**端口配置**：默认通过 `make_trainer_config()` 指定，Actor 使用 `--ip` 参数指定 Learner 的 IP 地址。

---

## 七、人类干预的完整处理链路

```
1. SpaceMouse 硬件输入
   └── pyspacemouse 读取 6-DOF 平移/旋转 + 按键状态
       文件: serl_robot_infra/franka_env/spacemouse/spacemouse_expert.py

2. SpacemouseIntervention Wrapper 检测非零输入
   └── 若 ||expert_action|| > 0.001 或 按键被按下 → intervened=True
       文件: serl_robot_infra/franka_env/envs/wrappers.py
       关键: info["intervene_action"] = new_action  ← 注入干预动作

3. Actor 循环中替换动作
   └── if "intervene_action" in info:
           actions = info.pop("intervene_action")   ← 覆盖智能体动作
       文件: examples/train_rlpd.py → actor()

4. 干预 transition 写入两个缓冲区
   └── data_store.insert(transition)       ← 写入在线缓冲区（所有步）
       intvn_data_store.insert(transition) ← 写入干预缓冲区（仅干预步）
       文件: examples/train_rlpd.py → actor()

5. Learner 50/50 混合采样训练
   └── 干预数据通过 demo_buffer 参与训练，指导策略学习人类行为
       文件: examples/train_rlpd.py → learner()
```

---

## 八、关键配置文件

每个实验任务有独立的配置文件：

| 文件 | 说明 |
|------|------|
| `examples/experiments/<task>/config.py` | 任务配置（相机序列号、末端位姿、奖励阈值、图像裁剪等） |
| `examples/experiments/<task>/run_actor.sh` | Actor 启动脚本 |
| `examples/experiments/<task>/run_learner.sh` | Learner 启动脚本 |
| `examples/experiments/<task>/wrapper.py` | 任务特定的环境 wrapper（自定义复位逻辑） |
| `examples/experiments/config.py` | 训练超参默认值（batch_size=256, cta_ratio=2 等） |
