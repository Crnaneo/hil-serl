# env.step(actions) 完整执行逻辑

## 概览

整个系统的入口是 `train_rlpd.py`，通过命令行参数 `--exp_name` 从 `CONFIG_MAPPING` 路由到对应实验配置，配置类负责构建多层 Wrapper 嵌套的环境。`env.step(actions)` 调用从最外层 Wrapper 逐层穿透到底层 `FrankaEnv` 与机器人硬件通信。

---

## 第零层：实验入口与环境构建

### 0.1 CONFIG_MAPPING 路由
**文件：** `examples/experiments/mappings.py`

所有实验配置统一注册在字典中，通过 `--exp_name` 参数选择：

```python
CONFIG_MAPPING = {
    "ram_insertion":        RAMInsertionTrainConfig,
    "usb_pickup_insertion": USBPickupInsertionTrainConfig,
    "object_handover":      ObjectHandoverTrainConfig,
    "egg_flip":             EggFlipTrainConfig,
}
```

**使用方式（以 RAM 插入为例）：**

```bash
# 启动学习器
python train_rlpd.py --learner --exp_name ram_insertion --demo_path ./demo_data/...
# 启动 Actor
python train_rlpd.py --actor --exp_name ram_insertion
```

**在 `train_rlpd.py` 中实例化配置：**

```python
from experiments.mappings import CONFIG_MAPPING

# 根据 --exp_name 取出对应 Config 类并实例化
config = CONFIG_MAPPING[FLAGS.exp_name]()   # e.g. RAMInsertionTrainConfig()
```

---

### 0.2 get_environment() 构建 Wrapper 栈
**文件：** `examples/experiments/ram_insertion/config.py`（各实验类似）

`config.get_environment()` 负责将所有 Wrapper 从内到外逐层套上，最终交给 `train_rlpd.py` 使用：

```python
def get_environment(self, fake_env=False, save_video=False, classifier=False):
    env = RAMEnv(fake_env=fake_env, config=EnvConfig())   # 底层 FrankaEnv 子类
    env = GripperCloseEnv(env)                            # 夹爪动作处理
    if not fake_env:
        env = SpacemouseIntervention(env)                 # 人类干预（真实机器人才加）
    env = RelativeFrame(env)                              # 绝对坐标 → 相对坐标
    env = Quat2EulerWrapper(env)                          # 四元数 → 欧拉角
    env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)  # 观测格式重组
    env = ChunkingWrapper(env, obs_horizon=1)             # 时间维度堆叠
    if classifier:
        env = MultiCameraBinaryRewardClassifierWrapper(env, reward_func)  # 奖励覆盖
    return env
```

**`EnvConfig` 配置了环境的关键参数：**

```python
class EnvConfig(DefaultEnvConfig):
    SERVER_URL = "http://127.0.0.2:5000/"    # 机器人服务器地址
    REALSENSE_CAMERAS = { ... }              # 相机序列号与分辨率
    IMAGE_CROP = { ... }                     # 图像裁剪区域
    TARGET_POSE = np.array([...])            # 目标位姿
    ACTION_SCALE = (0.01, 0.06, 1)           # xyz/旋转/夹爪缩放系数
    MAX_EPISODE_LENGTH = 100                 # 每幕最大步数
```

---

## Wrapper 层次结构（从内到外）

```
FrankaEnv / RAMEnv          ← 【最内层】底层机器人控制
    └── GripperCloseEnv     ← 夹爪动作处理（可选）
        └── SpacemouseIntervention  ← 人类干预注入
            └── RelativeFrame          ← 坐标系变换（绝对→相对）
                └── Quat2EulerWrapper          ← 四元数→欧拉角
                    └── SERLObsWrapper                 ← 观测格式重组（state拍平）
                        └── ChunkingWrapper                    ← 观测时间维度堆叠
                            └── MultiCameraBinaryRewardClassifierWrapper   ← 【最外层】奖励覆盖
```

以下按从内到外顺序逐层说明。

---

## 第一层（最内层）：RAMEnv / FrankaEnv.step()
**文件：**
- `examples/experiments/ram_insertion/wrapper.py`（任务特定子类）
- `serl_robot_infra/franka_env/envs/franka_env.py`（底层基类）

`RAMEnv` 继承自 `FrankaEnv`，负责任务特定的初始化与复位逻辑，`step()` 直接复用 `FrankaEnv.step()`。

### RAMEnv 扩展的内容

```python
class RAMEnv(FrankaEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.should_regrasp = False
        # 监听 F1 键 → 触发重新抓取流程
        listener = keyboard.Listener(on_press=on_press)
        listener.start()

    def go_to_reset(self, joint_reset=False):
        # 1. 切换到精确模式（PRECISION_PARAM）
        # 2. 先向上拉起，避免碰撞
        # 3. 随机扰动 xy 和 rz（如果 RANDOM_RESET=True），增加泛化
        # 4. 切回顺应模式（COMPLIANCE_PARAM）

    def regrasp(self):
        # 按 F1 时手动重新抓取 RAM 条的完整流程：
        # 上提 → 松开夹爪 → 等待放入 → 重新抓取 → 归位
```

`RAMEnv.reset()` 会检查 `should_regrasp` 标志，若为 True 先执行重抓，再执行 `go_to_reset()` 归位，最后读取初始观测。

---

### FrankaEnv.step() 执行的 6 个步骤

**步骤 1 — 动作解析与裁剪**

```python
action = np.clip(action, self.action_space.low, self.action_space.high)
# action shape = (7,)：[-1, 1] 范围的归一化数值
xyz_delta    = action[:3]    # x/y/z 位移增量
rotation_vec = action[3:6]   # rx/ry/rz 旋转增量（旋转向量形式）
gripper_act  = action[6]     # 夹爪：<-0.5关闭，>0.5打开
```

**步骤 2 — 计算目标位姿**

```python
self.nextpos[:3] = self.currpos[:3] + xyz_delta * self.action_scale[0]
self.nextpos[3:] = (
    Rotation.from_rotvec(action[3:6] * self.action_scale[1])
    * Rotation.from_quat(self.currpos[3:])
).as_quat()
# nextpos = [x, y, z, qx, qy, qz, qw]（绝对坐标，已做安全框裁剪）
```

**步骤 3 — 发送指令给机器人服务器（HTTP POST）**

```python
# 夹爪指令
requests.post(self.url + "close_gripper")  # 或 open_gripper

# 末端位姿指令
requests.post(self.url + "pose", json={"arr": nextpos.tolist()})
```

**步骤 4 — 控制频率等待**

```python
time.sleep(max(0, (1.0 / self.hz) - dt))
# hz=10 → 每步强制等待至 100ms，保证固定控制频率
```

**步骤 5 — 读取最新机器人状态**

```python
def _update_currpos(self):
    ps = requests.post(self.url + "getstate").json()
    self.currpos          = np.array(ps["pose"])       # 末端位姿 (7,)
    self.currvel          = np.array(ps["vel"])         # 末端速度 (6,)
    self.currforce        = np.array(ps["force"])       # 末端力   (3,)
    self.currtorque       = np.array(ps["torque"])      # 末端力矩 (3,)
    self.curr_gripper_pos = np.array(ps["gripper_pos"]) # 夹爪开合 (1,)
```

**步骤 6 — 构造观测，计算基础奖励并返回**

```python
def _get_obs(self):
    images = self.get_im()  # RealSense 相机 → 裁剪 → 缩放到 128×128
    return {
        "state": {
            "tcp_pose":     self.currpos,           # (7,) xyz+四元数
            "tcp_vel":      self.currvel,            # (6,)
            "gripper_pose": self.curr_gripper_pos,   # (1,)
            "tcp_force":    self.currforce,          # (3,)
            "tcp_torque":   self.currtorque,         # (3,)
        },
        "images": {
            "wrist_1": images["wrist_1"],  # (128,128,3)
            "wrist_2": images["wrist_2"],  # (128,128,3)
        }
    }

reward = self.compute_reward(ob)  # 基于位姿阈值；会被外层分类器覆盖
done = (路径长度 >= 最大步数) or reward or self.terminate
return ob, int(reward), done, False, {"succeed": reward}
```

---

## 第二层：机器人服务器（franka_server.py）
**文件：** `serl_robot_infra/robot_servers/franka_server.py`

Flask HTTP 服务，运行在实时控制 PC 上，把 HTTP 请求转为 ROS 话题。

```python
@webapp.route("/pose", methods=["POST"])
def pose():
    pos = np.array(request.json["arr"])  # 收到 [x, y, z, qx, qy, qz, qw]
    robot_server.move(pos)               # 发布 ROS PoseStamped
    return "Moved"

def move(self, pose):
    msg = geom_msg.PoseStamped()
    msg.pose.position    = geom_msg.Point(pose[0], pose[1], pose[2])
    msg.pose.orientation = geom_msg.Quaternion(pose[3], pose[4], pose[5], pose[6])
    self.eepub.publish(msg)
    # 发布到 ROS topic: /cartesian_impedance_controller/equilibrium_pose
```

ROS 机器人状态以 100Hz 持续推送，服务器通过订阅回调实时缓存：

```python
def _set_currpos(self, msg):
    tmatrix = np.array(list(msg.O_T_EE)).reshape(4, 4).T
    self.pos    = [xyz + quaternion]        # 从变换矩阵解析末端位姿
    self.force  = msg.K_F_ext_hat_K[:3]    # 末端力
    self.torque = msg.K_F_ext_hat_K[3:]    # 末端力矩
    self.vel    = self.jacobian @ self.dq   # 末端速度
```

`/getstate` 路由直接返回上述缓存数据，供 `FrankaEnv._update_currpos()` 拉取。

---

## 第三层：GripperCloseEnv（可选）
**文件：** `serl_robot_infra/franka_env/envs/wrappers.py`

用于固定夹爪初始状态（某些任务开始时需要强制关闭夹爪）。对 `step()` 基本透传，只在 `reset()` 时发送关夹爪指令。

---

## 第四层：SpacemouseIntervention.step()
**文件：** `serl_robot_infra/franka_env/envs/wrappers.py`

人类干预的核心层，决定执行策略动作还是人类动作。

**干预检测（`action()` 方法）：**

```python
def action(self, action):
    expert_a, buttons = self.expert.get_action()  # 读取 SpaceMouse
    self.left, self.right = tuple(buttons)

    intervened = False
    if np.linalg.norm(expert_a) > 0.001:    # 摇杆有位移 → 触发干预
        intervened = True
    if self.left:    # 左键按下 → 关闭夹爪
        gripper_action = np.random.uniform(-1, -0.9)
        intervened = True
    elif self.right: # 右键按下 → 打开夹爪
        gripper_action = np.random.uniform(0.9, 1)
        intervened = True

    if intervened:
        return expert_a, True   # 返回人类动作，标记已替换
    return action, False        # 返回策略动作，未替换
```

**干预执行（`step()` 方法）：**

```python
def step(self, action):
    new_action, replaced = self.action(action)  # 检测并决策
    obs, rew, done, truncated, info = self.env.step(new_action)  # 用选定动作执行
    if replaced:
        info["intervene_action"] = new_action  # 记录人类动作供上层识别
    info["left"] = self.left
    info["right"] = self.right
    return obs, rew, done, truncated, info
```

策略动作被静默替换，对上层 Wrapper 透明。

---

## 第五层：RelativeFrame（坐标系变换）
**文件：** `serl_robot_infra/franka_env/envs/relative_env.py`

```python
def transform_observation(self, obs):
    # 将绝对坐标转为相对 reset 时初始位置的偏移
    T_b_o = construct_homogeneous_matrix(obs["state"]["tcp_pose"])
    T_b_r = self.T_r_o_inv @ T_b_o    # 初始位姿的逆 × 当前位姿
    obs["state"]["tcp_pose"] = [relative_xyz + relative_quat]
    # reset 时永远输出 [0,0,0, 0,0,0,1]，之后输出相对偏移
```

让网络输入从 `[0,0,0,...]` 开始，避免学习绝对坐标，提升泛化性。

---

## 第六层：Quat2EulerWrapper（姿态格式转换）
**文件：** `serl_robot_infra/franka_env/envs/wrappers.py`

```python
obs["state"]["tcp_pose"] = np.concatenate(
    (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
)
# 四元数 (7维) → 欧拉角 (6维)，减少一维，避免四元数等价性问题
```

---

## 第七层：SERLObsWrapper（观测格式重组）
**文件：** `serl_launcher/serl_launcher/wrappers/serl_obs_wrappers.py`

```python
obs = {
    "state": flatten([tcp_pose(6), tcp_vel(6), gripper(1), force(3), torque(3)])
    # → 一个 (19,) 的平坦向量
    "wrist_1": (128, 128, 3),   # 图像从 images 字典提到顶层
    "wrist_2": (128, 128, 3),
}
```

将嵌套的 `state` 字典按 `proprio_keys` 顺序拼成一个向量，图像键提到顶层，统一数据格式供网络使用。

---

## 第八层：ChunkingWrapper（时间维度堆叠）
**文件：** `serl_launcher/serl_launcher/wrappers/chunking.py`

```python
# obs_horizon=1 时（HIL-SERL 的实际配置）：
# state  (19,)      → (1, 19)
# wrist_1 (128,128,3) → (1, 128, 128, 3)
```

内部用 `deque(maxlen=obs_horizon)` 维护观测历史。`obs_horizon=1` 时只保留当前帧，但统一增加了时间维度，方便未来扩展多帧输入。

---

## 第九层（最外层）：MultiCameraBinaryRewardClassifierWrapper（奖励覆盖）
**文件：** `serl_robot_infra/franka_env/envs/wrappers.py`

```python
def step(self, action):
    obs, rew, done, truncated, info = self.env.step(action)
    rew = self.reward_classifier_func(obs)   # 用分类器重新计算奖励
    # 忽略底层的位姿阈值奖励，以分类器视觉判断为准
    done = done or rew
    info['succeed'] = bool(rew)
    return obs, rew, done, truncated, info
```

分类器输入经过全部前序 Wrapper 处理后的 `obs`（含时间维度的图像+状态向量），输出 0/1 奖励信号。

---

## 完整执行时序

```
train_rlpd.py (Actor)
    env.step(actions)
        │
        ▼
MultiCameraBinaryRewardClassifierWrapper.step()  ← 【最外层】
    │ 先透传到内层，拿到 obs 后用分类器覆盖 reward
        │
        ▼
ChunkingWrapper.step()
    │ 维护观测历史队列，堆叠时间维度
        │
        ▼
SERLObsWrapper.observation()
    │ 把 state 字典拍平为 (19,) 向量
        │
        ▼
Quat2EulerWrapper.observation()
    │ 四元数→欧拉角
        │
        ▼
RelativeFrame.step()
    │ 绝对坐标→相对坐标，动作也做逆变换
        │
        ▼
SpacemouseIntervention.step()       ← 人类干预在此注入
    │ 读 SpaceMouse → 判断是否干预
    │ 干预：用人类动作替换策略动作
    │ 将 intervene_action 写入 info
        │
        ▼
GripperCloseEnv.step()（可选）
    │ 补齐夹爪维度
        │
        ▼
RAMEnv / FrankaEnv.step()           ← 【最内层】机器人硬件通信
    │ 1. 裁剪动作 → 计算目标位姿
    │ 2. HTTP POST /close_gripper 或 /open_gripper
    │ 3. HTTP POST /pose → {arr: [x,y,z,qx,qy,qz,qw]}
    │ 4. sleep(100ms) 等待机器人执行
    │ 5. HTTP POST /getstate → 读取最新关节/位姿/力
    │ 6. get_im() → 读取相机图像，裁剪缩放到128×128
    │ 7. 返回 (obs, reward, done, False, info)
        │
        ▼
franka_server.py（实时控制PC，Flask服务）
    │ /pose → robot_server.move() → 发布 ROS PoseStamped
    │ /getstate → 返回 FrankaState 数据
    │ /close_gripper → gripper_server.close()
        │
        ▼
笛卡尔阻抗控制器（ROS）
    │ 接收目标位姿 → 计算7个关节力矩
        │
        ▼
Franka 机械臂物理运动
```

---

## 最终返回值结构

```python
obs = {
    "state":   np.array, shape=(1, 19),      # 1帧 × 19维传感器数值
    "wrist_1": np.array, shape=(1, 128, 128, 3),
    "wrist_2": np.array, shape=(1, 128, 128, 3),
}
reward   = 0 或 1                             # 奖励分类器输出
done     = bool                               # 是否结束
truncated = False
info = {
    "succeed": bool,                          # 任务是否成功
    "intervene_action": np.array (7,),        # 存在时表示本步有人类干预
    "left": bool,                             # SpaceMouse 左键状态
    "right": bool,                            # SpaceMouse 右键状态
}
```
