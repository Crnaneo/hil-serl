import os
import jax
import jax.numpy as jnp

from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.demo.droid_env import (
    DroidGripperPenaltyWrapper,
    DroidLocalHorizonWrapper,
    DroidPolicyServerEnv,
    DroidRewardClassifierWrapper,
)
from experiments.demo.keyboard_signals import KeyboardSignalWrapper


class EnvConfig:
    """DROID-driven Cartesian policy server configuration."""

    # DROID connects here, receives metadata, and then repeatedly sends a
    # msgpack_numpy observation while blocking for one policy action.
    POLICY_SERVER_URL = os.environ.get(
        "HIL_SERL_POLICY_SERVER_URL", "ws://0.0.0.0:8000"
    )
    IMAGE_SIZE = 128

    # All three RGB views are policy inputs, matching the multi-camera setup in
    # HIL-SERL. DROID duplicates exterior_0 when a second exterior camera is
    # not configured; production training should configure both cameras.
    CAMERA_MAPPING = {
        "exterior_0": "observation/exterior_image_0_left",
        "exterior_1": "observation/exterior_image_1_left",
        "wrist": "observation/wrist_image_left",
    }

    # DROID owns the strict send-observation / wait-action / execute / sleep
    # cadence. A connection or session boundary terminates an episode, and the
    # local horizon below is the timeout backstop for episodes that never
    # trigger the classifier, Space, or Shift.
    # HIL-SERL paper-compatible policy/control target. DROID must be launched
    # with the same control_hz; the robot-side client owns the actual clock.
    CONTROL_HZ = 10.0
    # Replay uses (obs_t, command_t, obs_(t+2)) for both HIL and policy.
    # DROID still requests and executes a command on every observation.
    DROID_REPLAY_OBSERVATION_DELAY_STEPS = 2
    # Match the current DROID/NUC default. This controls downstream target
    # clipping, not the physical scale of the HIL-SERL policy action box.
    EEF_TARGET_LIMIT_MODE = os.environ.get(
        "HIL_SERL_EEF_TARGET_LIMIT_MODE", "unbounded"
    )
    # 达到该步数后 episode 以 failure 终止（等价旧 Franka 设置下的超时终止；
    # 150 步 + 起始帧即旧视频里的 151f）。由 DroidLocalHorizonWrapper 强制执行。
    MAX_EPISODE_LENGTH = 200

    # HIL-SERL's normalized EEF-frame action scale. These conservative values
    # match the original RAM-insertion setup and stay below DROID saturation.
    HIL_SERL_TRANSLATION_DELTA_SCALE = 0.01  # metres per policy step
    HIL_SERL_ROTATION_DELTA_SCALE = 0.06     # radians per policy step

    # RobotIKSolver constraints in droid-infra. The adapter divides physical
    # base-frame deltas by these values before sending normalized DROID actions.
    # DROID's IK uses these fixed conversion quanta (nominal internal rate
    # 15 Hz => 1.125 m/s and 2.25 rad/s at full normalized command).
    DROID_TRANSLATION_DELTA_SCALE = 0.075  # metres at |DROID action|=1
    DROID_ROTATION_DELTA_SCALE = 0.15      # radians at |DROID action|=1

    # Express pose relative to the first observation in each DROID session,
    # as in HIL-SERL's ego-centric proprioceptive representation.
    RELATIVE_POSE = True
    GRIPPER_MOTION_DEADBAND = 0.01

    # Hybrid SAC 的夹爪 DQN 只接受 {-1, 0, 1}（闭合/保持/张开）。
    # 人工接管和旧 demo 的第 7 维按符号解释：<0 闭合，=0 保持，>0 张开。
    GRIPPER_ACTION_DEADBAND = 0.0
    GRIPPER_OPEN_THRESHOLD = 0.9
    GRIPPER_PENALTY = -0.02


class TrainConfig(DefaultTrainingConfig):
    DROID_REPLAY_OBSERVATION_DELAY_STEPS = EnvConfig.DROID_REPLAY_OBSERVATION_DELAY_STEPS
    image_keys = ["exterior_0", "exterior_1", "wrist"]
    classifier_keys = ["exterior_0", "exterior_1", "wrist"]
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    # state dim: pose 6 + zero-reserved twist 6 + force 3 + torque 3 + gripper 1 = 19

    buffer_period = 200        # 落盘频率（调小以减少崩溃/重启时的数据丢失）
    checkpoint_period = 1000   # 检查点存储频率：到点只挂起，实际落盘推迟到下一次人工复位窗口
    steps_per_update = 50      # 多少步执行一次更新
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"
    gripper_action_deadband = EnvConfig.GRIPPER_ACTION_DEADBAND
    gripper_open_threshold = EnvConfig.GRIPPER_OPEN_THRESHOLD
    gripper_penalty = EnvConfig.GRIPPER_PENALTY
    # DroidPolicyServerEnv converts same-step hil_action into EEF command labels;
    # demo loading must not replace these labels with observed pose differences.
    intervention_joint_pose_slice = None
    intervention_action_scale = None

    def get_environment(
        self,
        fake_env=False,
        save_video=False,
        classifier=False,
        data_collection=False,
    ):
        # DROID owns the robot and cameras. This process is only the passive
        # policy server and Gym transition assembler.
        env = DroidPolicyServerEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=EnvConfig(),
        )
        if not fake_env:
            env = KeyboardSignalWrapper(env)
        # 本地步数上限必须包在 KeyboardSignalWrapper 之上：终止信号只能从本层
        # 发出，KeyboardSignalWrapper._boundary 才保持 False，复位泵会继续给
        # 挂起的 DROID 请求回零动作；包在其下会让复位泵死等一个 DROID 发不出
        # 的请求（见 DroidLocalHorizonWrapper 类注释）。
        # 采集场景（record_success_fail/record_demos，data_collection=True）
        # episode 由人工 Shift/空格或 DROID 会话边界结束，不启用本地截断：
        # 连续长失败段不会被 15s 强制打断，也免去多余的复位确认轮次。
        if not data_collection:
            env = DroidLocalHorizonWrapper(
                env, max_episode_length=EnvConfig.MAX_EPISODE_LENGTH
            )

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

            env = DroidRewardClassifierWrapper(env, reward_func)

        # 与 usb_pickup_insertion 等原生 learned-gripper 任务一致：
        # DQN 的即时奖励 = 任务奖励 + 夹爪切换惩罚。
        env = DroidGripperPenaltyWrapper(
            env,
            penalty=EnvConfig.GRIPPER_PENALTY,
        )

        return env
