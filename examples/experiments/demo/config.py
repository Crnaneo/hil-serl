import os
import jax
import jax.numpy as jnp
import numpy as np

from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.demo.wrapper import (
    CustomRobotEnv,
    GripperPenaltyWrapper,
    WSHumanIntervention,
    SignalTerminationWrapper,
    MultiCameraBinaryRewardClassifierWrapper,
)


class EnvConfig:
    """Environment configuration for WebSocket-based joint-angle robot."""

    # ─── WebSocket Endpoints ───
    WS_MODE = "server"
    STATE_URL = "ws://0.0.0.0:8765"   # State observation server (JSON + base64 images)
    ACTION_URL = "ws://0.0.0.0:18000"  # Action sending server (msgpack)

    # ─── Camera Mapping: env_key → server_key ───
    # Maps internal image key names to the WebSocket server's field names
    CAMERA_MAPPING = {
        "head": "front_camera",
        "wrist": "wrist_camera",
    }

    # ─── Episode ───
    MAX_EPISODE_LENGTH = 150
    DISPLAY_IMAGE = False
    CAMERA_READY_TIMEOUT = 30.0
    CAMERA_READY_CONSECUTIVE = 1
    CAMERA_FRAME_RETRY_TIMEOUT = 2.0
    WS_RETRY_DELAY = 0.2
    WS_RETRY_LOG_INTERVAL = 2.0
    WS_ACTION_RETRY_ON_DISCONNECT = True

    # ─── Control Rate（控制周期）───
    # 发出动作后等待机器人执行的小延时（秒）。
    # step() 中写法是 sleep(max(0, settle - send))，因此 send+settle 恒等于 max(settle, send)——
    # settle 实际是 send 的缓冲垫，send 在 settle 以内的抖动被完全吸收，不额外拖长周期。
    # 取 0.05：既覆盖机器人执行滞后，又在 125ms 周期内给 read 留出约 60ms 预算。
    # 若发现读到的状态仍滞后于实际动作可上调，但每上调 10ms 就等量挤占 read 预算。
    ACTION_SETTLE_DELAY = 0.06
    # 每步末尾补齐到 1/CONTROL_HZ，保证 Δt 恒定（RL 转移函数平稳性的前提）。
    # None 表示沿用 CustomRobotEnv 构造参数 hz（当前为 10）。
    #
    # 为什么从 10Hz 降到 8Hz（依据 5215 步实测）：
    #   env 内部耗时 p50 已达 110.7ms，本身就超出 10Hz 的 100ms 预算；
    #   实测周期落在 100±3ms 的仅 32.5%，guard 补齐量为 0 的步占 74.8%（守卫形同失效），
    #   排除复位停顿后的实际均频只有 5.74Hz。
    #   名义 10Hz 而实际 5.74Hz 且 CV=0.631，比诚实地钉死在 8Hz 更伤 critic：
    #   同一 joint_delta 在 100ms 与 315ms(p90) 下产生的状态变化差约 3 倍，
    #   转移函数不平稳会让 critic 退化成预测均值（表现为 predicted_qs 饱和成直线）。
    #   8Hz=125ms 的预算分配：pre 0.2 + max(settle,send) 50 + read ~60 + obs 1 + actor 侧 10.7。
    # 若把 CONTROL_HZ 调到 20，需同步把 ACTION_SCALE 减半、MAX_EPISODE_LENGTH 加倍。
    # 降到 8Hz 无需改 ACTION_SCALE（delta 是位置增量，执行到位即停，不随周期缩放）；
    # MAX_EPISODE_LENGTH 仍为 100 步，墙钟时长由 10s 变为 12.5s，步数语义不变。
    CONTROL_HZ = 10
    ENFORCE_CONTROL_PERIOD = True
    # 每隔多少步打印一次 [RATE] 实测控制频率与分段耗时（<=0 关闭）
    RATE_LOG_INTERVAL = 50
    # 训练时保留诊断输出；奖励器数据/演示采集会在 get_environment() 中关闭。
    DIAGNOSTIC_CONSOLE_LOG_ENABLED = True
    # 分段耗时明细是否写 CSV 文件（控制台仍打印均值）
    TIMING_LOG_ENABLED = True
    # CSV 输出目录（相对启动目录）：env_rate_*.csv 与 actor_timing_*.csv 均在此
    TIMING_LOG_DIR = "timing_logs"
    # 复用上一步末尾的状态来判断 follow_mode/mark，省掉每步一次多余的 get 往返。
    # 代价：人工接管的判定延迟一帧（约一个控制周期）。
    REUSE_STATE_FOR_FOLLOW_MODE = True

    # ─── Action Scaling ───
    # 前 6 维 SAC 输出 [-1,1] 比例，乘以该 scale 还原为关节角 delta。
    # 第 7 维由夹爪 DQN 输出 {-1,0,1}，作为离散目标指令原样发送，
    # 不再乘 0.15。机器人端必须将其解释为闭合/保持/张开，而非关节增量。
    ACTION_SCALE = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float64)

    # Hybrid SAC 的夹爪 DQN 只接受 {-1, 0, 1}（闭合/保持/张开）。
    # 人工接管和旧 demo 的第 7 维按符号解释：<0 闭合，=0 保持，>0 张开。
    GRIPPER_ACTION_DEADBAND = 0.0
    GRIPPER_OPEN_THRESHOLD = 0.9
    GRIPPER_PENALTY = -0.02

    # ─── Joint Workspace Limit（关节空间立方体限制）───
    # 用两个对角顶点（6 维关节旋转角，弧度）定义机械臂允许的活动区域。
    # step() 发送动作前会预测“当前关节角 + delta”，若超出该区域则裁剪 delta，
    # 保证机器人只在立方体内移动（夹爪维不受限）。
    # ⚠️ 请按实际任务空间修改（可用 demo 数据统计各关节范围后留裕量）。
    JOINT_SPACE_LOW = np.array(
        [-0.85,-2.05,-0.2,-0.8,-1.9,-0.8], dtype=np.float64
    )
    JOINT_SPACE_HIGH = np.array(
        [0.85,3.14,1.8,0.8,2.35,0.8], dtype=np.float64
    )
    JOINT_SPACE_CLIP_ENABLED = True


class TrainConfig(DefaultTrainingConfig):
    image_keys = ["head", "wrist"]
    classifier_keys = ["head", "wrist"]
    proprio_keys = ["joint_pose", "joint_vel", "joint_effort", "gripper_pose"]
    # state dim: 7 + 7 + 7 + 1 = 22

    buffer_period = 200        # 落盘频率（调小以减少崩溃/重启时的数据丢失）
    checkpoint_period = 1000   # 检查点存储频率：到点只挂起，实际落盘推迟到下一次人工复位窗口
    steps_per_update = 50      # 多少步执行一次更新
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"
    gripper_action_deadband = EnvConfig.GRIPPER_ACTION_DEADBAND
    gripper_open_threshold = EnvConfig.GRIPPER_OPEN_THRESHOLD
    gripper_penalty = EnvConfig.GRIPPER_PENALTY
    # Gym Dict flatten 后的 state 布局：gripper[0], effort[1:8],
    # joint_pose[8:15], joint_vel[15:22]。旧人工示范载入时用该区间的
    # obs/next_obs 差分修复历史上的 t0->t2 动作错配。
    intervention_joint_pose_slice = (8, 15)
    intervention_action_scale = EnvConfig.ACTION_SCALE

    def get_environment(
        self,
        fake_env=False,
        save_video=False,
        classifier=False,
        data_collection=False,
    ):
        env_config = EnvConfig()

        # 奖励器数据和人工演示应忠实记录实机动作：不按关节空间边界修正
        # 零动作/策略动作，也不在屏幕上打印高频诊断信息。人工动作仍按
        # raw_joint_delta / ACTION_SCALE 保存，超过 [-1, 1] 时保持原始比例。
        if data_collection:
            env_config.DIAGNOSTIC_CONSOLE_LOG_ENABLED = False
            env_config.JOINT_SPACE_CLIP_ENABLED = False

        # 底层机器人环境 (WebSocket通信)
        env = CustomRobotEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=env_config,
        )

        # 人工干预层 (仅真实环境)
        if not fake_env:
            env = WSHumanIntervention(env)

            # WebSocket 人工终止信号：
            # reward==1 表示成功并给予终止奖励；mark==1 表示强制失败终止。
            # 必须位于 WSHumanIntervention 外层，才能读取其写入 info 的最新信号；
            # 同时位于视觉分类器内层，使 mark 强制失败不会被分类器改判为成功。
            env = SignalTerminationWrapper(env)

        # 观测重组: state dict → flat vector, images提升到顶层
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)

        # 时间维度堆叠 (obs_horizon=1)：给每个观测加 frame-stack 维度 (H,W,C)->(1,H,W,C)
        # MemoryEfficientReplayBuffer 依赖该维度识别帧堆叠数，缺失会导致采样 transpose 维度错乱
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

        # 视觉奖励分类器
        if classifier:
            classifier_func = load_classifier_func(
                key=jax.random.PRNGKey(0),
                sample=env.observation_space.sample(),
                image_keys=self.classifier_keys,
                # 相对 config 文件定位到 examples/classifier_ckpt，避免依赖运行目录
                checkpoint_path=os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", "..", "classifier_ckpt")
                ),
            )

            def reward_func(obs):
                sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
                logit = classifier_func(obs)
                return int(sigmoid(logit).item() > 0.8)

            env = MultiCameraBinaryRewardClassifierWrapper(env, reward_func)

        # 与 usb_pickup_insertion 等原生 learned-gripper 任务一致：
        # DQN 的即时奖励 = 任务奖励 + 夹爪切换惩罚。
        env = GripperPenaltyWrapper(
            env,
            penalty=env_config.GRIPPER_PENALTY,
            open_threshold=env_config.GRIPPER_OPEN_THRESHOLD,
        )

        return env
