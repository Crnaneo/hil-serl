import os
import json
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
from experiments.demo.droid_rtc_env import DroidRTCServerEnv


class EnvConfig:
    """DROID-driven Cartesian policy server configuration."""

    # Current DROID uses independent RTC inference and executed-event sockets.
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

    # DROID owns RTC acquisition, inference scheduling and execution slots.
    # The local horizon counts accepted execution transitions as a backstop
    # for episodes without a classifier, Space or Shift terminal signal.
    # HIL-SERL paper-compatible policy/control target. DROID must be launched
    # with the same control_hz; the robot-side client owns the actual clock.
    CONTROL_HZ = 10.0
    RTC_ENABLED = os.environ.get("HIL_SERL_DROID_RTC", "1") == "1"
    # RTC already provides the actual pre/post-command observations. Do not
    # apply the old consecutive-request two-frame pairing a second time.
    DROID_REPLAY_OBSERVATION_DELAY_STEPS = 0 if RTC_ENABLED else 2
    RTC_CAMERA_MAPPING = json.loads(os.environ.get("HIL_SERL_RTC_CAMERA_MAPPING", json.dumps({
        "exterior_0": "37322041_left", "exterior_1": "37818728_left", "wrist": "19006932_left",
    })))
    # Match the current native Cartesian impedance backend. This controls target
    # clipping, not the physical scale of the HIL-SERL policy action box.
    EEF_TARGET_LIMIT_MODE = os.environ.get(
        "HIL_SERL_EEF_TARGET_LIMIT_MODE", "bounded"
    )
    # 达到该步数后 episode 以 failure 终止（等价旧 Franka 设置下的超时终止；
    # 150 步 + 起始帧即旧视频里的 151f）。由 DroidLocalHorizonWrapper 强制执行。
    MAX_EPISODE_LENGTH = 200

    # Compatibility metadata / legacy adapter defaults only. RTC takes its
    # actual physical scale from DROID initialization and per-message fields.
    # Policy, wire and replay actions stay normalized in [-1,1].
    ACTION_SCALE = 0.2
    HIL_SERL_TRANSLATION_DELTA_SCALE = ACTION_SCALE
    HIL_SERL_ROTATION_DELTA_SCALE = ACTION_SCALE
    DROID_TRANSLATION_DELTA_SCALE = ACTION_SCALE
    DROID_ROTATION_DELTA_SCALE = ACTION_SCALE

    # Mirror droid-infra/config/fr3/cartesian_impedance.json so replay labels
    # describe the final workspace-clipped target, including near boundaries.
    DROID_WORKSPACE_MIN = (-1.0, -1.0, -0.1)
    DROID_WORKSPACE_MAX = (1.0, 1.0, 1.5)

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
    DROID_RTC_ENABLED = EnvConfig.RTC_ENABLED
    EXPLICIT_NEXT_OBSERVATIONS = True
    DROID_REPLAY_OBSERVATION_DELAY_STEPS = EnvConfig.DROID_REPLAY_OBSERVATION_DELAY_STEPS
    image_keys = ["exterior_0", "exterior_1", "wrist"]
    classifier_keys = ["exterior_0", "exterior_1", "wrist"]
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    # state dim: pose 6 + measured twist 6 + force 3 + torque 3 + gripper 1 = 19

    # 200 步 episode 的稀疏奖励：0.97^200≈0.002 几乎传不回起点，0.99^200≈0.13。
    # 只在本任务覆盖，DefaultTrainingConfig 保持原版 0.97。
    discount = 0.99
    buffer_period = 200        # 落盘频率（调小以减少崩溃/重启时的数据丢失）
    checkpoint_period = 1000   # 检查点存储频率（到点立即保存）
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
        # DROID owns robot/camera IO; the RTC adapter serves inference and
        # independently assembles Gym transitions from execution feedback.
        env_type = DroidRTCServerEnv if self.DROID_RTC_ENABLED else DroidPolicyServerEnv
        env = env_type(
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
        obs_formatter = env.observation

        # 时间维度堆叠 (obs_horizon=1)：给每个观测加 frame-stack 维度 (H,W,C)->(1,H,W,C)
        # MemoryEfficientReplayBuffer 依赖该维度识别帧堆叠数，缺失会导致采样 transpose 维度错乱
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
        if self.DROID_RTC_ENABLED:
            # Pure transform shared by independent inference and replay pre-obs;
            # do not mutate ChunkingWrapper's live observation-history deque.
            env.unwrapped.format_observation = lambda obs: {
                key: value[None] for key, value in obs_formatter(obs).items()
            }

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
