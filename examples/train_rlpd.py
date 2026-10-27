#!/usr/bin/env python3
# =============================================================================
# 【主训练入口】train_rlpd.py
# 文件功能：
#   HIL-SERL 的主训练脚本，实现 RLPD 算法并支持人类干预。
#   下边包括两个和并运行的节点：
#
#   【★ Actor 节点】(--actor)：
#     - 与真实 Franka 机器人环境交互。
#     - 智能体自主采样动作或人类干预输入动作。
#     - 将 transition 写入在线缓冲区（actor_env）和干预缓冲区（actor_env_intvn）。
#     - 通过 agentlace.TrainerClient 将数据发送到学习器，并接收最新策略。
#
#   【★ Learner 节点】(--learner)：
#     - 启动 agentlace.TrainerServer，在后台线程中接收 Actor 数据。
#     - 预加载人类示范数据到 demo_buffer。
#     - 执行 RLPD：50/50 采样在线数据和示范数据，高 UTD 的 SAC 训练。
#     - 定期将新策略参数推送到 Actor。
#
# 使用方式：
#   启动学习器：  python train_rlpd.py --learner --exp_name xxx --demo_path xxx
#   启动 Actor： python train_rlpd.py --actor  --exp_name xxx
# =============================================================================

import glob
import time
import datetime
import cv2
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import shutil
import pickle as pkl
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches
from serl_launcher.utils.gripper_utils import discretize_gripper_command
from experiments.demo.droid_rtc_env import require_rtc_replay
from serl_launcher.utils.policy_diagnostics import ActionDiagnostics, sample_policy_actions

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import (
    ExplicitNextImageReplayBufferDataStore,
    MemoryEfficientReplayBufferDataStore,
)

from experiments.mappings import CONFIG_MAPPING
from experiments.demo.droid_env import EEF_CONTROL_PROTOCOL, require_replay_action_scale
from experiments.demo.held_transition import HeldTransitionWriter
from experiments.demo.two_frame_replay import TwoFrameReplay
from experiments.demo.episode_metadata import MASK_SEMANTICS_VERSION
from experiments.demo.run_records import ReplayChunkWriter, EpisodeJournal, load_evaluation_plan

FLAGS = flags.FLAGS

# ---- 命令行参数定义 ----
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")   # 学习器模式
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")     # Actor 模式
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer(
    "pretrain_steps", 0,
    "Learner gradient steps allowed on already-loaded data before the "
    "per-transition throttle applies (warm-up for fresh networks).",
)
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_string("eval_plan", None, "JSON plan of fixed layout trial IDs and placement instructions.")
flags.DEFINE_boolean("eval_deterministic", False, "Evaluate arm policy mode instead of sampling; recorded in results.")
flags.DEFINE_string("episode_records_dir", "episode_records", "Durable episode and evaluation JSONL records.")
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_boolean("action_diagnostics", True, "Record per-step action/distribution diagnostics.")
flags.DEFINE_string("action_diagnostics_dir", "timing_logs", "Action JSONL output directory.")

# ─── 每轮轨迹视频（actor 专用）───
flags.DEFINE_boolean(
    "episode_video",
    True,
    "actor 每跑完一个 DROID session 就保存一个三相机 mp4。",
)
flags.DEFINE_string(
    "episode_video_dir", "episode_videos", "每轮轨迹视频的输出目录（相对启动目录）。"
)
flags.DEFINE_integer(
    "episode_video_scale", 2, "视频里每路相机图像的放大倍数（128 → 256 取 2）。"
)

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


# ---- JAX 设备配置（支持多 GPU）----
devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)  # 将模型复制到所有设备


def print_green(x):
    """绿色日志——**仅用于任务成功**的提示。"""
    return print("\033[92m {}\033[00m".format(x))


def print_red(x):
    """红色日志——**仅用于任务结束/失败**的提示（以及致命配置错误）。"""
    return print("\033[91m {}\033[00m".format(x))


def print_yellow(x):
    """黄色日志——用于运行时信息：耗时统计、策略同步、复位引导等。"""
    return print("\033[93m {}\033[00m".format(x))


def _discretize_single_gripper_action(action, deadband=0.5):
    """Map a 7-D single-arm action's gripper component to {-1, 0, 1}."""
    action = np.asarray(action).copy()
    if action.shape != (7,):
        raise ValueError(
            f"single-arm learned-gripper action must have shape (7,), got {action.shape}"
        )
    action[-1] = float(discretize_gripper_command(action[-1], deadband))
    return action


def _prepare_transition_for_replay(
    transition,
    setup_mode,
    gripper_deadband=0.5,
    align_intervention_action=False,
    joint_pose_slice=None,
    action_scale=None,
):
    """Normalize a transition to the replay action semantics.

    DROID ``hil_action`` labels are already normalized command labels and
    must retain their Cartesian magnitude in both online and demo replay.
    """
    transition = transition.copy()
    if align_intervention_action:
        if joint_pose_slice is None or action_scale is None:
            raise ValueError(
                "joint_pose_slice and action_scale are required to align demo actions"
            )
        start, stop = joint_pose_slice
        if stop - start < 6:
            raise ValueError("joint_pose_slice must contain at least six arm joints")
        obs_state = np.asarray(transition["observations"]["state"]).reshape(-1)
        next_state = np.asarray(
            transition["next_observations"]["state"]
        ).reshape(-1)
        scale = np.asarray(action_scale)
        aligned_action = np.asarray(transition["actions"]).copy()
        # Repair only the six arm dimensions.  The gripper component is a DQN
        # semantic command and is discretized separately below.
        joint_delta = next_state[start:stop] - obs_state[start:stop]
        aligned_action[:6] = joint_delta[:6] / scale[:6]
        transition["actions"] = aligned_action

    if setup_mode == "single-arm-learned-gripper":
        transition["actions"] = _discretize_single_gripper_action(
            transition["actions"], deadband=gripper_deadband
        )

    if setup_mode in (
        "single-arm-learned-gripper",
        "dual-arm-learned-gripper",
    ):
        infos = transition.get("infos", {})
        penalty = transition.get("grasp_penalty", infos.get("grasp_penalty"))
        if penalty is None:
            # Legacy data without a stored discrete command-switch event cannot
            # be reconstructed reliably from continuous gripper motion.  Zero
            # is preferable to guessing from delayed feedback, which repeatedly
            # penalizes multi-step motion and sign noise.
            penalty = 0.0
        transition["grasp_penalty"] = float(np.asarray(penalty))
    return transition


def _require_two_frame_replay(transition, source, action_scale=None):
    info = transition.get("infos") or {}
    if info.get("replay_observation_delay_steps") != 2:
        raise ValueError(
            f"{source}: DROID two-frame replay requires newly recorded "
            "(obs_t, action_t, obs_(t+2)) data; old one-frame data cannot be mixed"
        )
    if action_scale is not None:
        require_replay_action_scale(transition, action_scale, source)


def _require_configured_replay(transition, source, action_scale):
    if getattr(config, "DROID_RTC_ENABLED", False):
        require_rtc_replay(transition, source)
    elif getattr(config, "DROID_REPLAY_OBSERVATION_DELAY_STEPS", 1) == 2:
        _require_two_frame_replay(transition, source, action_scale)


# ─────────────────────────────────────────────────────────────────────────────
# 每轮轨迹视频录制：单帧 = DROID 三路相机 + 状态面板
# ─────────────────────────────────────────────────────────────────────────────

_VIDEO_FONT = cv2.FONT_HERSHEY_SIMPLEX
_VIDEO_PANEL_W = 460       # 右侧数据面板宽度（能装下 7 个 ±0.000 格式的数）
_VIDEO_PANEL_MIN_H = 280   # 数据面板至少需要的高度；图像不够高时给左侧补黑边
_VC_TEXT = (235, 235, 235)
_VC_DIM = (150, 150, 150)
_VC_POLICY = (0, 200, 0)    # BGR 绿：策略自主控制
_VC_HUMAN = (0, 165, 255)   # BGR 橙：人工干预中


class EpisodeVideoRecorder:
    """把一个 episode 的多相机拼接帧攒在内存，episode 结束时写出一个 mp4。

    单帧布局：[各路相机按 image_keys 横向拼接 | 右侧数据面板]。
    DROID 任务即两路外部相机、腕部相机、末端位姿/动作/干预状态。

    数据面板里的三类信息全部取自已在内存的量（obs / actions / 包装层属性），
    不额外读机器人、不跑神经网络，因此每步成本只有 cv2 绘字的亚毫秒级开销。
    写盘只发生在 episode 结束时——此刻 actor 正在等人工复位，属于死时间，
    因此不会挤占控制周期，[ACTOR] 的稳态频率不受影响。
    """

    def __init__(self, image_keys, out_dir, fps, scale=2, enabled=True):
        self.image_keys = list(image_keys or [])
        self.out_dir = os.path.abspath(out_dir)
        self.fps = max(float(fps), 1.0)
        self.scale = max(int(scale), 1)
        self.enabled = bool(enabled) and len(self.image_keys) > 0
        self.frames = []
        self.episode_idx = 0
        if self.enabled:
            os.makedirs(self.out_dir, exist_ok=True)

    @staticmethod
    def _single_frame_rgb(img):
        """剥掉 ChunkingWrapper 的 frame-stack 维，取最新一帧 (H,W,3) RGB。"""
        arr = np.asarray(img)
        while arr.ndim > 3:
            arr = arr[-1]
        return arr

    @staticmethod
    def _fmt_vec(vec, fmt="{:+.2f}"):
        """把向量排成定宽一行；None 返回 n/a（开局帧没有动作/绝对角）。"""
        if vec is None:
            return "n/a"
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        return " ".join(fmt.format(float(x)) for x in arr)

    def _build_text_panel(self, height, meta):
        """右侧数据面板：干预状态 + 末端位姿（绝对/相对）+ 本步动作。"""
        panel = np.full((height, _VIDEO_PANEL_W, 3), 30, dtype=np.uint8)
        if meta is None:
            # episode 起始帧：此刻还没执行过动作，只标一个分隔
            cv2.putText(panel, "EPISODE START (after reset)", (14, 34),
                        _VIDEO_FONT, 0.52, _VC_DIM, 1, cv2.LINE_AA)
            return panel

        human = bool(meta.get("intervened"))
        lines = [
            (f"step {int(meta.get('step', 0)):3d} / {int(meta.get('max_step', 0))}",
             0.55, _VC_TEXT, 1),
            # 当前这一步的控制权归属：橙字 = 人在接管，绿字 = 策略自主
            ("HUMAN INTERVENTION" if human else "POLICY (autonomous)",
             0.58, _VC_HUMAN if human else _VC_POLICY, 2),
            ("-- EEF pose (m / rad) --", 0.40, _VC_DIM, 1),
            ("abs " + self._fmt_vec(meta.get("tcp_abs")), 0.38, _VC_TEXT, 1),
            ("rel " + self._fmt_vec(meta.get("tcp_rel")), 0.38, _VC_TEXT, 1),
            (f"gripper {float(meta.get('gripper', 0.0)):+.3f}", 0.40, _VC_TEXT, 1),
            ("-- action --", 0.40, _VC_DIM, 1),
            # nrm = replay 动作；delta = 按 DROID 尺度换算出的 m/rad 增量
            ("nrm " + self._fmt_vec(meta.get("action")), 0.38, _VC_TEXT, 1),
            ("delta " + self._fmt_vec(meta.get("action_real"), "{:+.3f}"),
             0.38, _VC_TEXT, 1),
            (f"reward {meta.get('reward', 0)}   return "
             f"{float(meta.get('ret', 0.0)):.1f}", 0.40, _VC_DIM, 1),
        ]
        y = 30
        for text, sc, color, th in lines:
            cv2.putText(panel, text, (14, y), _VIDEO_FONT, sc, color, th, cv2.LINE_AA)
            y += 25
        return panel

    def _compose(self, obs, meta=None):
        """拼成一张 [相机图 | 数据面板] 的 BGR 帧（供 cv2.VideoWriter 直接写）。"""
        tiles = []
        for key in self.image_keys:
            if key not in obs:
                continue
            rgb = self._single_frame_rgb(obs[key])
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                continue
            bgr = np.ascontiguousarray(rgb[..., ::-1].astype(np.uint8))  # RGB→BGR
            if self.scale > 1:
                h, w = bgr.shape[:2]
                bgr = cv2.resize(
                    bgr, (w * self.scale, h * self.scale),
                    interpolation=cv2.INTER_NEAREST,
                )
            # 相机名标在左上角（先描黑边再写白字，浅色背景也看得清）
            cv2.putText(bgr, key, (6, 20), _VIDEO_FONT, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, key, (6, 20), _VIDEO_FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(bgr)
        if not tiles:
            return None
        # 各路分辨率不一致时补黑边，保证横向拼接不报错
        h = max(t.shape[0] for t in tiles)
        tiles = [
            t if t.shape[0] == h else np.concatenate(
                [t, np.zeros((h - t.shape[0], t.shape[1], 3), dtype=np.uint8)], axis=0
            )
            for t in tiles
        ]
        left = np.concatenate(tiles, axis=1)
        # 图像比数据面板矮时补黑边，保证整个 episode 的帧尺寸恒定
        height = max(left.shape[0], _VIDEO_PANEL_MIN_H)
        if left.shape[0] < height:
            left = np.concatenate(
                [left, np.zeros((height - left.shape[0], left.shape[1], 3), np.uint8)],
                axis=0,
            )
        return np.concatenate([left, self._build_text_panel(height, meta)], axis=1)

    def add(self, obs, meta=None):
        """记一帧。meta=None 表示 episode 起始帧（尚未执行动作）。"""
        if not self.enabled:
            return
        frame = self._compose(obs, meta)
        if frame is not None:
            self.frames.append(frame)

    def save(self, success: bool):
        """写出当前 episode 的 mp4 并清空缓存；返回路径（未启用/无帧/失败返回 None）。"""
        if not self.enabled:
            return None
        self.episode_idx += 1
        frames, self.frames = self.frames, []
        if not frames:
            return None
        tag = "success" if success else "failure"
        name = (
            f"ep{self.episode_idx:04d}"
            f"_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
            f"_{tag}_{len(frames)}f.mp4"
        )
        path = os.path.join(self.out_dir, name)
        h, w = frames[0].shape[:2]
        try:
            writer = cv2.VideoWriter(
                path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
            if not writer.isOpened():
                raise RuntimeError("cv2.VideoWriter 打开失败（缺 mp4v 编码器？）")
            for frame in frames:
                writer.write(frame)
            writer.release()
        except Exception as e:
            print_red(f"[VIDEO] 第 {self.episode_idx} 轮视频保存失败: {e}")
            return None
        return path


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    """
    【Actor 节点 - 与环境交互并收集数据】
    功能：
      - 使用当前策略采样动作和执行环境交互。
      - 检测 info 中的 "intervene_action"：若存在则说明人类正在干预。
      - 将所有 transition 写入 data_store（在线缓冲区）。
      - 将被人类干预的 transition 额外写入 intvn_data_store（干预缓冲区）。
      - 通过 TrainerClient 将数据发送到学习器，并接收最新策略。
    参数：
      agent: SAC 策略网络
      data_store: 【在线缓冲区】存储所有 transition
      intvn_data_store: 【人类干预缓冲区】存储被干预的 transition
      env: 水果Framka 机器人 Gym 环境
      sampling_rng: JAX PRNG Key
    """
    learned_single_gripper = config.setup_mode == "single-arm-learned-gripper"
    gripper_deadband = getattr(config, "gripper_action_deadband", 0.5)
    rtc = bool(getattr(getattr(env, "unwrapped", env), "rtc_enabled", False))

    action_log = ActionDiagnostics(FLAGS.action_diagnostics_dir) if FLAGS.action_diagnostics else None
    if action_log is not None and action_log.file is not None:
        print_yellow(f"[ACTOR] 动作诊断写入 {action_log.path}")

    wrapper = env
    classifier_version = "unavailable"
    while wrapper is not None:
        if "classifier_version" in vars(wrapper):
            classifier_version = wrapper.classifier_version
            break
        wrapper = vars(wrapper).get("env")
    journal = EpisodeJournal(FLAGS.episode_records_dir, {
        "mode": "evaluation" if FLAGS.eval_checkpoint_step else "training",
        "checkpoint_path": FLAGS.checkpoint_path,
        "checkpoint": (f"checkpoint_{FLAGS.eval_checkpoint_step}" if FLAGS.eval_checkpoint_step else
                       checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
                       if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path) else None),
        "seed": FLAGS.seed, "max_episode_length": int(getattr(env.unwrapped, "max_episode_length", 0)),
        "mask_semantics_version": MASK_SEMANTICS_VERSION if FLAGS.exp_name == "demo" else "experiment_default",
        "classifier_version": classifier_version, "discount": config.discount,
        "eval_deterministic": FLAGS.eval_deterministic if FLAGS.eval_checkpoint_step else None,
    })
    print_yellow(f"[ACTOR] 回合记录写入 {journal.path}")

    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []
        action_log_step = 0
        active_trial = None
        eval_video = EpisodeVideoRecorder(
            image_keys=config.image_keys, out_dir=FLAGS.episode_video_dir,
            fps=getattr(env.unwrapped, "hz", 10), scale=FLAGS.episode_video_scale,
            enabled=FLAGS.episode_video,
        )
        try:
            trials = load_evaluation_plan(FLAGS.eval_plan, FLAGS.eval_n_trajs)
            journal.write("evaluation_plan", trials=trials)
            ckpt = checkpoints.restore_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=FLAGS.eval_checkpoint_step,
            )
            agent = agent.replace(state=ckpt)
            if rtc:
                rtc_rng = [sampling_rng]
                def rtc_eval_policy(policy_obs):
                    rtc_rng[0], key = jax.random.split(rtc_rng[0])
                    actions, distribution = sample_policy_actions(
                        agent, policy_obs, seed=key, deterministic=FLAGS.eval_deterministic,
                        diagnostics=action_log is not None,
                    )
                    return actions, f"checkpoint:{FLAGS.eval_checkpoint_step}", distribution
                env.unwrapped.set_policy(rtc_eval_policy)

            for episode, trial in enumerate(trials):
                active_trial = trial
                print_yellow(f"[评估 {trial['trial_id']}] {trial['layout_id']}: {trial['placement']}")
                # A fixed-layout plan also requires confirmation before the first trial.
                obs, _ = env.reset(**({"options": {"confirm_reset": True}} if FLAGS.eval_plan else {}))
                eval_video.add(obs)
                done = False
                valid_steps = intervention_steps = 0
                start_time = time.time()
                while not done:
                    if rtc:
                        actions, distribution = np.zeros(7, dtype=np.float32), None
                    else:
                        sampling_rng, key = jax.random.split(sampling_rng)
                        actions, distribution = sample_policy_actions(
                            agent, obs, seed=key, deterministic=FLAGS.eval_deterministic,
                            diagnostics=action_log is not None,
                        )
                    sampled_action = np.asarray(actions).copy()
                    if learned_single_gripper:
                        actions = _discretize_single_gripper_action(actions, deadband=gripper_deadband)
                    submitted_action = actions.copy()
                    next_obs, reward, terminated, truncated, info = env.step(actions)
                    done = bool(terminated or truncated)
                    valid = bool(info.get("transition_valid", True))
                    intervened = valid and ("intervene_action" in info or info.get("hil_action_valid", False))
                    valid_steps += int(valid)
                    intervention_steps += int(intervened)
                    if action_log is not None:
                        action_log.write(
                            step=action_log_step, policy_version=(info.get("policy_version") if rtc
                                                                else {"checkpoint": FLAGS.eval_checkpoint_step}),
                            distribution=info.get("policy_diagnostics") if rtc else distribution,
                            sampled_action=info.get("replay_action") if rtc else sampled_action,
                            submitted_action=None if rtc else submitted_action,
                            executed_action=info.get("intervene_action", info.get("executed_policy_action", actions)),
                            wire_action=info.get("policy_wire_action"), intervened=intervened,
                            valid=valid, done=done, source="rtc_feedback" if rtc else "eval", context=info,
                        )
                    eval_video.add(next_obs)
                    action_log_step += 1
                    obs = next_obs
                elapsed = time.time() - start_time
                success = bool(info.get("succeed", reward))
                journal.episode(info, **trial, recorded_success=success, human_success=None,
                                intervention_steps=intervention_steps, valid_steps=valid_steps,
                                autonomous=intervention_steps == 0, elapsed_s=elapsed)
                active_trial = None
                video_path = eval_video.save(success)
                if video_path:
                    journal.write("video", trial_id=trial["trial_id"], path=video_path)
                success_counter += int(success)
                if success:
                    time_list.append(elapsed)
                print(f"recorded success: {success_counter}/{episode + 1}; intervention steps: {intervention_steps}")
            print(f"recorded success rate (includes assisted trials): {success_counter / len(trials):.3f}")
            if time_list:
                print(f"successful-trial average time: {np.mean(time_list):.2f}s")
        finally:
            try:
                if rtc:
                    env.unwrapped.pause_policy()
                if active_trial is not None:
                    journal.write("evaluation_aborted", **active_trial)
            finally:
                journal.close()
                if action_log is not None:
                    action_log.close()
        return

    # ---- 可选：从检查点恢复起始步（断点续训）----
    # 依据 checkpoint_path/buffer/transitions_{step}.pkl 的最大 step 推断续训起点。
    # 注意：目录存在但没有 pkl（上次未跑到 buffer_period 就退出）时必须回退到 0，
    # 否则 glob 结果为空、取 [-1] 会 IndexError。
    start_step = 0
    if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path):
        buffer_files = natsorted(
            glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl"))
        )
        if buffer_files:
            try:
                start_step = (
                    int(os.path.basename(buffer_files[-1])[12:-4]) + 1
                )
                print_yellow(f"从 buffer 推断 actor 起始步: {start_step}")
            except ValueError:
                print_yellow(
                    f"无法从 {os.path.basename(buffer_files[-1])} 解析步数，actor 从 0 开始"
                )
        else:
            print_yellow("checkpoint_path 下无 buffer/*.pkl，actor 从 step 0 开始")
    else:
        if FLAGS.checkpoint_path:
            # 传了参数但目录不存在：相对路径按进程 CWD 解析，与脚本位置无关。
            # 此时不会加载历史 checkpoint/buffer，但后续 transition 仍会落到该
            # 路径下新建的目录（落盘条件只查 is not None），并非完全不落盘。
            print_red(
                f"[actor] --checkpoint_path={FLAGS.checkpoint_path!r} 在当前工作"
                f"目录 {os.getcwd()} 下不存在：不会加载历史 checkpoint/buffer，"
                f"actor 从 step 0 开始；首个 buffer_period 到点时会自动新建该目录"
                f"并正常落盘 transition（首次启动属正常行为，可忽略）。"
                f"若本意是续用已有数据，请重启并改为绝对路径或从正确目录启动"
            )
        else:
            print_red(
                "[actor] 未传 --checkpoint_path，transition 不会落盘！"
                "若需保留采集数据请重启并指定新的 --checkpoint_path"
            )

    # 将在线缓冲区和干预缓冲区注册到 TrainerClient
    datastore_dict = {
        "actor_env": data_store,             # 【在线缓冲区】连接到学习器的 replay_buffer
        "actor_env_intvn": intvn_data_store, # 【人类干预缓冲区】连接到学习器的 demo_buffer
    }

    # 建立与学习器的网络连接（数据发送 + 策略接收）
    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=3000,
    )

    # 学习器将新策略参数推送到 Actor 时的回调
    _recv_count = [0]
    # Publish the immutable agent and its local receive ID atomically so an
    # asynchronous callback cannot mislabel the model used by an inference.
    _policy_snapshot = [(agent, 0)]
    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))
        _recv_count[0] += 1
        _policy_snapshot[0] = (agent, _recv_count[0])
        # 诊断：确认 actor 在初始网络之后是否持续收到 learner 的策略更新
        if _recv_count[0] == 1 or _recv_count[0] % 10 == 0:
            print_yellow(f"[actor recv] 已收到第 {_recv_count[0]} 次策略更新")

    client.recv_network_callback(update_params)#策略更新回调

    _rtc_actor_step = [start_step]
    if rtc:
        rtc_rng = [sampling_rng]
        def rtc_policy(policy_obs):
            inference_agent, version = _policy_snapshot[0]
            diagnostics = None
            if _rtc_actor_step[0] < config.random_steps:
                actions = env.action_space.sample()
            else:
                rtc_rng[0], key = jax.random.split(rtc_rng[0])
                actions, diagnostics = sample_policy_actions(inference_agent, policy_obs, seed=key,
                                                  deterministic=False, diagnostics=action_log is not None)
            if learned_single_gripper:
                actions = _discretize_single_gripper_action(actions, deadband=gripper_deadband)
            return actions, version, diagnostics
        env.unwrapped.set_policy(rtc_policy)

    transitions = []       # 待保存的在线 transition 列表
    demo_transitions = []  # 待保存的人类干预 transition 列表
    chunk_writer = ReplayChunkWriter(FLAGS.checkpoint_path)

    obs, _ = env.reset()
    done = False

    # ─── 每个 DROID session 录一个三相机视频 ───
    ep_video = EpisodeVideoRecorder(
        image_keys=config.image_keys,
        out_dir=FLAGS.episode_video_dir,
        fps=getattr(env.unwrapped, "hz", 10),
        scale=FLAGS.episode_video_scale,
        enabled=FLAGS.episode_video,
    )
    if ep_video.enabled:
        print_yellow(
            f"[VIDEO] 每轮轨迹视频输出到 {ep_video.out_dir}（帧内布局 "
            f"{' | '.join(ep_video.image_keys)} | 数据面板，{ep_video.fps:.0f}fps）"
        )
    ep_video.add(obs)  # episode 起始帧（尚未执行动作，无 meta）

    # 前 6 维乘 DROID scale 还原为 Cartesian m/rad delta；第 7 维
    # 在视频中显示 HIL-SERL 内部的 {-1,0,1} 夹爪指令。
    _act_scale = np.asarray(getattr(env.unwrapped, "action_scale", 1.0), dtype=np.float64)
    _max_ep_len = int(getattr(env.unwrapped, "max_episode_length", 0) or 0)

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False  # 当前步是否已干预
    intervention_count = 0      # episode 内干预次数
    intervention_steps = 0      # episode 内干预步数

    # 新 DROID hil_action 和策略动作均为 obs_t 对应的命令标签。
    # 非 RTC 两帧 replay 只延后 next_observations，不把 action 错配到 obs_(t+1)。
    _two_frame_replay = (
        TwoFrameReplay(config.discount)
        if getattr(config, "DROID_REPLAY_OBSERVATION_DELAY_STEPS", 1) == 2
        else None
    )

    def _commit_transition(
        obs_in, action_in, next_obs_in, reward_in, done_in, info_in,
        to_intvn, grasp_penalty_override=None,
    ):
        """按 replay schema 组装 transition 并写入缓冲区。

        obs_in/action_in/next_obs_in 全部显式传入，以支持两帧 replay 的重配对。
        to_intvn=True 时额外写入干预/demo 缓冲区。grasp_penalty_override 用于
        携带被配对命令自身的夹爪惩罚（而非当前步的）。
        """
        tr = dict(
            observations=obs_in,
            actions=action_in,
            next_observations=next_obs_in,
            rewards=reward_in,
            masks=float(info_in.get("bootstrap_mask", 1.0 - done_in)),
            dones=bool(done_in or info_in.get("bootstrap_mask") == 0.0),
        )
        tr = _prepare_transition_for_replay(
            tr,
            setup_mode=config.setup_mode,
            gripper_deadband=gripper_deadband,
        )
        gp = grasp_penalty_override
        if gp is None:
            gp = info_in.get("grasp_penalty")
        if learned_single_gripper:
            if gp is None:
                raise RuntimeError(
                    "single-arm learned-gripper transition is missing "
                    "info['grasp_penalty']; check DroidGripperPenaltyWrapper"
                )
            tr["grasp_penalty"] = float(gp)
        elif gp is not None:
            tr["grasp_penalty"] = float(gp)
        # 所有有效 transition 进 online 缓冲；干预步额外拷贝到 干预/demo 缓冲。
        data_store.insert(tr)
        logged_tr = copy.deepcopy(tr)
        if info_in.get("replay_schema") or info_in.get("mask_semantics_version"):
            logged_tr["infos"] = {key: copy.deepcopy(value) for key, value in info_in.items()
                                  if key != "replay_observations"}
        elif "replay_observation_delay_steps" in info_in:
            logged_tr["infos"] = {
                "replay_observation_delay_steps": info_in["replay_observation_delay_steps"],
                "action_step": info_in.get("action_step"),
                "replay_next_action_step": info_in.get("replay_next_action_step"),
                "policy_eef_delta_scale": info_in.get("policy_eef_delta_scale"),
                "droid_eef_delta_scale": info_in.get("droid_eef_delta_scale"),
            }
        transitions.append(logged_tr)
        if to_intvn:
            intvn_data_store.insert(tr)
            demo_transitions.append(copy.deepcopy(logged_tr))

    held_writer = HeldTransitionWriter(_commit_transition)

    # ─── 每步分段耗时统计（诊断一轮 200ms 到底花在哪里）───
    # 与 wrapper.py 的 [RATE] 日志互补：
    #   [ACTOR] 统计 actor 循环的四大块（推理 / env.step / buffer 写入 / 复位等待）
    #   [RATE]  统计 env.step 内部的四段（发动作 / 小延时 / 读状态 / 构造 obs）
    ACTOR_TIMING_INTERVAL = 50  # 每多少步打印一次区间均值（<=0 关闭）
    _seg_acc = {
        "infer": 0.0,       # 策略推理（sample_actions）
        "env_step": 0.0,    # env.step（含 wrapper 链与 WebSocket 往返）
        "buffer": 0.0,      # transition 构造 + deepcopy + insert
        "video": 0.0,       # 视频帧拼接（每步，亚毫秒）
        "reset_wait": 0.0,  # episode 结尾的人工复位等待 + 视频写盘（仅 done 时发生）
        "dump": 0.0,        # 落盘 pickle（仅 buffer_period 到点时发生）
        "total": 0.0,
    }
    _seg_n = [0]

    # 分段耗时明细落盘（每步一行 CSV），与 wrapper 的 env_rate_*.csv 同目录便于对齐
    _timing_log = None
    if ACTOR_TIMING_INTERVAL > 0:
        try:
            _tl_dir = "timing_logs"
            os.makedirs(_tl_dir, exist_ok=True)
            _tl_path = os.path.join(
                _tl_dir, f"actor_timing_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            )
            # buffering=1 行缓冲，进程异常退出也不丢已写行
            _timing_log = open(_tl_path, "a", buffering=1, encoding="utf-8")
            _timing_log.write(
                "wall_time,step,total_ms,infer_ms,env_step_ms,"
                "buffer_ms,video_ms,reset_wait_ms,dump_ms\n"
            )
            print_yellow(f"[ACTOR] 分段耗时明细写入 {_tl_path}")
        except Exception as e:
            print_red(f"[ACTOR] 无法创建耗时日志文件，仅控制台输出: {e}")
            _timing_log = None

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    step = start_step - 1
    try:
        for step in pbar:
            _rtc_actor_step[0] = step
            timer.tick("total")
            _t0 = time.time()
            inference_agent, policy_version = _policy_snapshot[0]
            distribution = None
            action_source = "random" if step < config.random_steps else "policy"

            with timer.context("sample_actions"):
                if rtc:
                    actions = np.zeros(7, dtype=np.float32)
                elif step < config.random_steps:
                    # 在随机探索阶段，地扩入随机动作
                    actions = env.action_space.sample()#最开始保证随机的均匀性 能随机探索（但实际执行的时候有演示数据 会跳过这里）
                else:
                    sampling_rng, key = jax.random.split(sampling_rng)
                    # 策略网络采样动作
                    actions, distribution = sample_policy_actions(
                        inference_agent, obs, seed=key, deterministic=False,
                        diagnostics=action_log is not None,
                    )
                sampled_action = np.asarray(actions).copy()
                if learned_single_gripper:
                    # Hybrid policy already returns {-1,0,1}; doing this explicitly also
                    # makes random exploration and future callers obey the DQN action set.
                    actions = _discretize_single_gripper_action(
                        actions, deadband=gripper_deadband
                    )
            _t_infer = time.time()
            submitted_action = np.asarray(actions).copy()

            # Step environment
            with timer.context("step_env"):

                next_obs, reward, done, truncated, info = env.step(actions) #在执行更新的时候会检测有没有人类干预
                _t_env = time.time()
                #这一步底下具体做了什么 控制链路
                if "left" in info:
                    info.pop("left")
                if "right" in info:
                    info.pop("right") #清除spacemouse的多余数据

                transition_valid = bool(info.get("transition_valid", True))
                replay_obs = info.pop("replay_observations", obs)
                if _two_frame_replay is not None and info.get("eef_control_protocol") != EEF_CONTROL_PROTOCOL:
                    raise ValueError(
                        "Two-frame replay requires the DROID v3 EEF control protocol"
                    )

                # DROID 环境用 obs_t.hil_action_valid 判断本步接管，并将
                # obs_t.hil_action 转成 EEF 系归一化动作；此处直接用于 replay。
                # 此时已拿到 obs_t+1；两帧 replay 只延后 next_obs，不晚移标签。
                if transition_valid and "intervene_action" in info:
                    actions = info.pop("intervene_action")  # 用人类动作覆盖智能体动作
                    if learned_single_gripper:
                        actions = _discretize_single_gripper_action(
                            actions, deadband=gripper_deadband
                        )
                    intervention_steps += 1
                    if not already_intervened:
                        intervention_count += 1
                    already_intervened = True
                else:
                    # RTC v2: replay_action is the action the policy sampled at the
                    # inference observation stored as this row's obs, like
                    # synchronous HIL-SERL. Base-frame/workspace clipping stays part
                    # of the environment. The legacy adapter only reports the
                    # executed command.
                    replay_action = info.get("replay_action", info.get("executed_policy_action"))
                    if transition_valid and replay_action is not None:
                        actions = np.asarray(replay_action).copy()
                    already_intervened = False

                running_return += reward
                if transition_valid:
                    if _two_frame_replay is not None and info.get("eef_control_protocol") == EEF_CONTROL_PROTOCOL:
                        completed = _two_frame_replay.push(dict(
                            observations=obs, actions=np.asarray(actions).copy(),
                            next_observations=next_obs, rewards=reward,
                            masks=float(info.get("bootstrap_mask", 1.0 - done)),
                            dones=bool(done or truncated or info.get("bootstrap_mask") == 0.0),
                            infos=info.copy(),
                        ))
                        if completed is not None:
                            _commit_transition(
                                completed["observations"], completed["actions"],
                                completed["next_observations"], completed["rewards"],
                                completed["dones"], completed["infos"],
                                to_intvn=bool(completed["infos"].get("hil_action_valid")),
                                grasp_penalty_override=completed.get("grasp_penalty"),
                            )
                    else:
                        # 默认同帧命令标签路径。延后一步写入，本轮在空步上结束时
                        # 改由这一行承载终止（HeldTransitionWriter）。
                        held_writer.valid(
                            replay_obs, actions, next_obs, reward, bool(done or truncated), info,
                            already_intervened,
                        )
                elif _two_frame_replay is not None:
                    _two_frame_replay.reset()
                elif done or truncated:
                    held_writer.empty_end(reward, bool(done), info)

                action_stats = {}
                if action_log is not None:
                    action_stats = action_log.write(
                        step=step, policy_version=(info.get("policy_version") if rtc else {"receive_id": policy_version}),
                        distribution=info.get("policy_diagnostics") if rtc else distribution,
                        sampled_action=info.get("replay_action") if rtc else sampled_action,
                        submitted_action=None if rtc else submitted_action, executed_action=actions,
                        wire_action=info.get("policy_wire_action"),
                        intervened=already_intervened, valid=transition_valid,
                        done=bool(done or truncated), source="rtc_feedback" if rtc else action_source,
                        context=info,
                    )
                _t_buf = time.time()
                obs = next_obs
                # 本步视频帧：数据全部取自已在内存的量，不额外读机器人。
                # actions 是实际存入 replay 的 EEF-frame 动作；前 6 维乘
                # HIL-SERL scale 后是 EEF 系物理增量。
                _state_vec = np.asarray(next_obs["state"]).reshape(-1)
                _wire_action = np.asarray(actions, dtype=np.float64).copy()
                _step_scale = np.asarray(info.get("execution_action_scale", _act_scale), dtype=np.float64)
                _wire_action[:6] *= _step_scale[:6]
                _wire_action[6] = discretize_gripper_command(_wire_action[6])
                ep_video.add(
                    next_obs,
                    {
                        "step": getattr(env.unwrapped, "curr_path_length", 0),
                        "max_step": _max_ep_len,
                        "tcp_abs": getattr(env.unwrapped, "curr_cartesian_position", None),
                        # Alphabetical Gym Dict flattening: gripper[0], force[1:4],
                        # pose[4:10], torque[10:13], reserved velocity[13:19].
                        "tcp_rel": _state_vec[4:10],
                        "gripper": float(_state_vec[0]) if _state_vec.size else 0.0,
                        "action": actions,
                        "action_real": _wire_action,
                        "reward": reward,
                        "ret": running_return,
                        "intervened": already_intervened,
                    },
                )
                _t_vid = time.time()
                _t_reset = _t_vid  # 未结束 episode 时无复位开销
                if done or truncated:#结束的收尾
                    # Persist before reset, video encoding or network logging can block/fail.
                    chunk_writer.flush(step, transitions, demo_transitions)
                    _ep_success = bool(info.get("succeed", False))
                    journal.episode(info, actor_step=step, intervention_steps=intervention_steps,
                                    intervention_count=intervention_count, recorded_success=_ep_success)
                    info["episode"]["intervention_count"] = intervention_count
                    info["episode"]["intervention_steps"] = intervention_steps
                    # succeed 是 bool，wandb 无法绘曲线；额外发一份 float 以便看成功率
                    info["success"] = float(_ep_success)
                    stats = {"environment": info}  # send stats to the learner to log， 给日志写干预数据
                    client.request("send-stats", stats)
                    # 写出本轮轨迹视频（写盘落在 episode 结尾，不影响稳态控制周期）
                    _vid_path = ep_video.save(_ep_success)
                    if _vid_path:
                        print_yellow(f"[VIDEO] 已保存本轮轨迹视频 {_vid_path}")
                    pbar.set_description(f"last return: {running_return}")
                    running_return = 0.0#重置参数
                    intervention_count = 0
                    intervention_steps = 0
                    already_intervened = False
                    client.update()
                    # KeyboardSignalWrapper handles Space reset confirmation and
                    # keeps DROID HIL responsive during the manual reset.
                    if _ep_success:
                        print_green("[任务成功] 请复位后重新按下并释放空格。")
                    elif info.get("mark", 0) == 1:
                        print_red("[任务失败 (f/Shift)] 请复位后重新按下并释放空格。")
                    elif info.get("termination_reason") == "operator_stop":
                        print_yellow("[提前停止 (t，mask=1)] 请复位后重新按下并释放空格。")
                    else:
                        print_red("[Episode 结束] 请复位后重新按下并释放空格。")
                    obs, _ = env.reset()
                    if _two_frame_replay is not None:
                        _two_frame_replay.reset()
                    ep_video.add(obs)  # 下一 episode 的起始帧（无 meta）
                    _t_reset = time.time()

            if (
                step > 0
                and config.buffer_period > 0
                and step % config.buffer_period == 0
                and FLAGS.checkpoint_path is not None  # 未传 --checkpoint_path 时跳过落盘，避免崩溃
            ):#给缓冲区写数据
                chunk_writer.flush(step, transitions, demo_transitions)

            timer.tock("total")

            # ─── 分段耗时汇总：每 ACTOR_TIMING_INTERVAL 步打印一次区间均值 ───
            _t_end = time.time()
            _d_infer = _t_infer - _t0
            _d_env = _t_env - _t_infer
            _d_buf = _t_buf - _t_env
            _d_video = _t_vid - _t_buf
            _d_reset = _t_reset - _t_vid
            _d_dump = _t_end - _t_reset
            _d_total = _t_end - _t0
            _seg_acc["infer"] += _d_infer
            _seg_acc["env_step"] += _d_env
            _seg_acc["buffer"] += _d_buf
            _seg_acc["video"] += _d_video
            _seg_acc["reset_wait"] += _d_reset
            _seg_acc["dump"] += _d_dump
            _seg_acc["total"] += _d_total
            _seg_n[0] += 1
            if _timing_log is not None:
                try:
                    _timing_log.write(
                        f"{_t_end:.3f},{step},{_d_total * 1000:.2f},"
                        f"{_d_infer * 1000:.2f},{_d_env * 1000:.2f},"
                        f"{_d_buf * 1000:.2f},{_d_video * 1000:.2f},"
                        f"{_d_reset * 1000:.2f},{_d_dump * 1000:.2f}\n"
                    )
                except Exception:
                    pass  # 日志写入失败不影响训练
            if ACTOR_TIMING_INTERVAL > 0 and _seg_n[0] >= ACTOR_TIMING_INTERVAL:
                n = _seg_n[0]
                avg = {k: v / n * 1000.0 for k, v in _seg_acc.items()}  # 转毫秒
                # 稳态周期：排除 episode 结尾的人工复位与落盘尖峰
                steady = avg["infer"] + avg["env_step"] + avg["buffer"] + avg["video"]
                print_yellow(
                    f"[ACTOR] 近 {n} 步均值 total={avg['total']:.1f}ms | "
                    f"infer={avg['infer']:.1f} env_step={avg['env_step']:.1f} "
                    f"buffer={avg['buffer']:.1f} video={avg['video']:.1f} "
                    f"reset_wait={avg['reset_wait']:.1f} "
                    f"dump={avg['dump']:.1f} | 稳态(不含复位/落盘)={steady:.1f}ms "
                    f"→ {1000.0 / max(steady, 1e-6):.2f}Hz"
                )
                for k in _seg_acc:
                    _seg_acc[k] = 0.0
                _seg_n[0] = 0

            if step % config.log_period == 0:
                stats = {"timer": timer.get_average_times()}
                if action_stats:
                    stats["action_diagnostics"] = action_stats
                client.request("send-stats", stats)

    finally:
        try:
            try:
                if rtc:
                    env.unwrapped.pause_policy()
            finally:
                held_writer.flush_pending()
                chunk_writer.flush(max(step, 0), transitions, demo_transitions)
                journal.write("segment_end", actor_step=step, reason="actor_exit")
        finally:
            journal.close()
            if action_log is not None:
                action_log.close()
            if _timing_log is not None:
                _timing_log.close()



##############################################################################


def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    【★ 学习器节点 - 读取缓冲区并训练策略】
    实现 RLPD（Reinforcement Learning with Prior Data）训练循环。
    流程：
      1. 启动 TrainerServer，后台线程接收 Actor 发来的在线 transition
      2. 等待 replay_buffer 填充到 training_starts
      3. 发送初始策略给 Actor
      4. 创建 50/50 采样迭代器：一半在线 + 一半示范
      5. 训练循环：n-1 次 Critic 更新 + 1 次 Critic+Actor+Temperature 更新
      6. 定期将新策略参数发布给 Actor
    参数：
      rng: JAX PRNG Key
      agent: SAC 策略网络
      replay_buffer: 【在线缓冲区】存储在线交互的 transition
      demo_buffer: 【人类干预缓冲区】存储人类示范和干预 transition
      wandb_logger: WandB 日志记录器
    """
    _latest = (checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
               if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path) else None)
    start_step = int(os.path.basename(_latest)[11:]) + 1 if _latest else 0
    step = start_step

    # ─── 大/小检查点策略 ───
    # 每 BIG_CKPT_PERIOD 步保存一个大检查点（永久保留）；
    # 每 checkpoint_period 步保存一个小检查点，只保留最新大检查点之后的，其余删除。
    BIG_CKPT_PERIOD = 5000

    # ─── 数据节流：限制"梯度步 / 新增环境步"比例 ───
    # learner 默认全速跑（本机 ~17.7 it/s），而 actor 只有 ~1.7 步/s，
    # 比例高达 10:1，等于把同一批极少的 online 数据反复训练上千次 → 记忆式过拟合
    # （表现为 critic_loss→0 但成功率不涨）。这里强制 learner 等待 actor 产出新数据。
    # 实际 critic UTD = GRAD_STEPS_PER_ENV_STEP × cta_ratio；取 2 时为 2×2=4。
    # 配额是累计式的：actor 复位/异常期间没有新数据，learner 用完余额后自动停在
    # 节流等待里，数据恢复后自动继续，因此无需单独的"复位暂停"信令。
    GRAD_STEPS_PER_ENV_STEP = 2        # 每条新 online transition 最多允许的梯度步数，可调
    THROTTLE_ENABLED = True            # 关掉即恢复原版全速训练行为
    _last_utd_msg = [""]               # UTD 日志去重，避免刷屏

    def stats_callback(type: str, payload: dict) -> dict:
        """接收 Actor 发来的统计信息并记录到 WandB。"""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # 创建学习器服务器（在后台线程中接收 Actor 数据）
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    # 注册两个缓冲区（Actor 发送的数据将自动分流写入对应缓冲区）
    server.register_data_store("actor_env", replay_buffer)       # 【在线缓冲区】
    server.register_data_store("actor_env_intvn", demo_buffer)   # 【人类干预缓冲区】
    server.start(threaded=True)

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts: #在buffer数据达到初始值的时候再开始训练（实际逻辑是上面 底下就是显示一个填充条），轮询等待
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # 记录训练开始时的累计插入数，节流逻辑只统计"本次运行新增"的数据。
    # 用 num_inserted 而非 len()：len() 到 replay_buffer_capacity 后不再增长，
    # 会让节流误判为"没有新数据"而永久卡住 learner。
    online_inserts_at_start = replay_buffer.num_inserted

    # 将初始策略网络参数发布给 Actor
    server.publish_network(agent.state.params)
    print_yellow("sent initial network to actor")

    # 【RLPD 核心】创建 50/50 采样迭代器：一半在线 + 一半示范
    # 50/50 sampling from RLPD, half from demo and half from online experience
    delayed_replay = (getattr(config, "EXPLICIT_NEXT_OBSERVATIONS", False)
                      or getattr(config, "DROID_REPLAY_OBSERVATION_DELAY_STEPS", 1) == 2)
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,  # 全部 batch 的一半来自在线交互
            "pack_obs_and_next_obs": not delayed_replay,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,  # 全部 batch 的一半来自示范数据
            "pack_obs_and_next_obs": not delayed_replay,
        },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()

    def _get_big_ckpt_steps(ckpt_dir: str) -> set:
        """读取已记录的大检查点步数集合（跨重启持久化）。"""
        marker = os.path.join(ckpt_dir, "big_checkpoints.txt")
        if not os.path.exists(marker):
            return set()
        with open(marker) as f:
            return {int(line.strip()) for line in f if line.strip()}

    def _add_big_ckpt(ckpt_dir: str, step: int) -> None:
        """记录一个大检查点步数到标记文件。"""
        marker = os.path.join(ckpt_dir, "big_checkpoints.txt")
        with open(marker, "a") as f:
            f.write(f"{step}\n")

    def _cleanup_checkpoints(ckpt_dir: str) -> None:
        """清理检查点：大检查点永久保留，小检查点只保留最新大检查点之后的。"""
        if not os.path.isdir(ckpt_dir):
            return
        recorded_big = _get_big_ckpt_steps(ckpt_dir)

        all_steps = []
        for name in os.listdir(ckpt_dir):
            if not name.startswith("checkpoint_"):
                continue
            try:
                all_steps.append(int(name[len("checkpoint_"):]))
            except ValueError:
                continue
        if not all_steps:
            return

        # 大检查点：有标记记录 或 步数为 BIG_CKPT_PERIOD 的整数倍（兼容旧检查点）
        big_steps = {
            s for s in all_steps if s in recorded_big or s % BIG_CKPT_PERIOD == 0
        }
        latest_big = max(big_steps) if big_steps else 0

        for s in all_steps:
            if s in big_steps:
                continue
            if s <= latest_big:
                shutil.rmtree(
                    os.path.join(ckpt_dir, f"checkpoint_{s}"), ignore_errors=True
                )
                print_yellow(f"[learner] 清理旧小检查点 checkpoint_{s}")

    def _save_ckpt(cur_step: int, reason: str, is_big: bool = False) -> None:
        """落盘当前 agent 权重。

        大检查点（is_big=True）永久保留并记录到 big_checkpoints.txt；
        小检查点在每次保存后自动清理：只保留最新大检查点之后的。
        """
        if not FLAGS.checkpoint_path:
            return
        ckpt_dir = os.path.abspath(FLAGS.checkpoint_path)
        # keep 设大值，删除策略完全由 _cleanup_checkpoints 管理
        checkpoints.save_checkpoint(
            ckpt_dir, agent.state, step=cur_step, keep=100000
        )
        if is_big:
            _add_big_ckpt(ckpt_dir, cur_step)
            print_yellow(
                f"[learner] ★ 大检查点已保存 step={cur_step}（{reason}），永久保留"
            )
        else:
            print_yellow(f"[learner] 小检查点已保存 step={cur_step}（{reason}）")
        _cleanup_checkpoints(ckpt_dir)
    
    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        # ─── 数据节流：梯度步不得超过 (新增 online 数据量 × GRAD_STEPS_PER_ENV_STEP) ───
        _throttle_start = None
        while THROTTLE_ENABLED and (step - start_step) > FLAGS.pretrain_steps + (
            GRAD_STEPS_PER_ENV_STEP
            * max(replay_buffer.num_inserted - online_inserts_at_start, 1)
        ):
            if _throttle_start is None:
                _throttle_start = time.time()
            elif time.time() - _throttle_start > 60:
                print_red(
                    f"[learner] 已等待 actor 新数据 60s+（online inserts="
                    f"{replay_buffer.num_inserted}），"
                    "请确认 actor 存活且未长时间处于人工复位"
                )
                _throttle_start = time.time()
            time.sleep(0.05)

        # 【高 UTD 训练】: n-1 次纯 Critic 更新 + 1 次全网络更新
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                # 采样 batch：50% 在线缓冲区 + 50% 示范/干预缓冲区
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)  # 拼接得到完整 batch

            with timer.context("train_critics"):
                # 只更新 Critic（减少 CPU-GPU 传输次数）
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )
        #一次全网络更新
        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            # 全网络更新：Critic + Actor + Temperature
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        # 定期将新策略参数客发给 Actor（根据配置的训练步数）
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)
            # 诊断：确认 learner 循环内的定期 publish 确实在发生
            print_yellow(f"[learner publish] 已在 step {step} 推送策略给 actor")

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)
            # 过拟合指标：本次运行的梯度步 / 本次运行新增的 online 数据量
            # （critic UTD = 该值 × cta_ratio）
            online_size = len(replay_buffer)
            new_online = max(replay_buffer.num_inserted - online_inserts_at_start, 1)
            grad_per_env = (step - start_step) / new_online
            wandb_logger.log(
                {
                    "online_buffer_size": online_size,
                    "grad_steps_per_env_step": grad_per_env,
                },
                step=step,
            )
            _utd_msg = (
                f"[UTD] online_buffer={online_size} (+{new_online}), "
                f"grad/env≈{grad_per_env:.1f}"
            )
            # 只在数值变化时打印，避免刷屏
            if _utd_msg != _last_utd_msg[0]:
                _last_utd_msg[0] = _utd_msg
                print_yellow(_utd_msg)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            _save_ckpt(step, "到点保存", is_big=(step % BIG_CKPT_PERIOD == 0))


##############################################################################


def main(_):
    """
    【主入口函数 - 初始化并启动 Actor 或 Learner 节点】
    根据命令行参数 --actor 或 --learner 启动对应节点。

    Learner 节点流程：
      1. 创建 replay_buffer（在线缓冲区）和 demo_buffer（人类干预缓冲区）
      2. 从 --demo_path 加载人类示范数据预填充 demo_buffer
      3. 可选：从历史检查点恢复缓冲区数据（断点续训）
      4. 调用 learner() 开始 RLPD 训练循环

    Actor 节点流程：
      1. 创建 QueuedDataStore（用于发送数据到学习器）
      2. 调用 actor() 开始与环境交互并收集数据
    """
    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    # 创建机器人 Gym 环境（学习器使用 fake_env，只用于构造观测/动作空间）
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=True,
    )
    env = RecordEpisodeStatistics(env)

    rng, sampling_rng = jax.random.split(rng)
    
    # 根据任务模式选择对应的 SAC 智能体变体
    if config.setup_mode == 'single-arm-fixed-gripper' or config.setup_mode == 'dual-arm-fixed-gripper':   
        # 【标准 SAC】单臂/双臂，夹爪固定（不学习夹爪策略）
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == 'single-arm-learned-gripper':
        # 【Hybrid SAC 单臂】夹爪策略可学习（匹配扰止惩罚）
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            critic_ensemble_size=getattr(config, "critic_ensemble_size", 2),
            critic_subsample_size=getattr(config, "critic_subsample_size", None),
            target_q_max=getattr(config, "target_q_max", None),
        )
        include_grasp_penalty = True
    elif config.setup_mode == 'dual-arm-learned-gripper':
        # 【Hybrid SAC 双臂】双臂+关联夹爪策略可学习
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # 将智能体复制到所有设备（支持多 GPU 并行训练）
    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree_map(jnp.array, agent), sharding.replicate()
    )

    if (FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path)
            and checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)) is None):
        # Data (buffer/demo_buffer) without network checkpoints: fresh networks
        # trained on the saved transitions (see --pretrain_steps).
        print_yellow(f"{FLAGS.checkpoint_path} has no network checkpoint: starting fresh networks on its saved data.")
    elif (FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path)
          and not FLAGS.eval_checkpoint_step):
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        )[11:]
        print_yellow(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        """Create image replay with an exact next frame for delayed DROID data."""
        buffer_type = (
            ExplicitNextImageReplayBufferDataStore
            if (getattr(config, "EXPLICIT_NEXT_OBSERVATIONS", False)
                or getattr(config, "DROID_REPLAY_OBSERVATION_DELAY_STEPS", 1) == 2)
            else MemoryEfficientReplayBufferDataStore
        )
        replay_buffer = buffer_type(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        # set up wandb and logging
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        # 【学习器模式】创建在线缓冲区和人类干预缓冲区
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        # 【人类干预缓冲区】存储人类示范和干预 transition
        buffer_type = (
            ExplicitNextImageReplayBufferDataStore
            if (getattr(config, "EXPLICIT_NEXT_OBSERVATIONS", False)
                or getattr(config, "DROID_REPLAY_OBSERVATION_DELAY_STEPS", 1) == 2)
            else MemoryEfficientReplayBufferDataStore
        )
        demo_buffer = buffer_type(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )

        assert FLAGS.demo_path is not None
        gripper_deadband = getattr(config, "gripper_action_deadband", 0.5)
        joint_pose_slice = getattr(config, "intervention_joint_pose_slice", None)
        intervention_action_scale = getattr(
            config, "intervention_action_scale", None
        )
        align_intervention_action = (
            joint_pose_slice is not None and intervention_action_scale is not None
        )
        # record_demos 保存 hil_action 转换后的命令标签，直接加载，不施加幅度增益。
        # 预载人类示范数据到 demo_buffer（最开始的预存储）
        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    if buffer_type is ExplicitNextImageReplayBufferDataStore:
                        _require_configured_replay(transition, path, env.unwrapped.action_scale)
                    transition = _prepare_transition_for_replay(
                        transition,
                        setup_mode=config.setup_mode,
                        gripper_deadband=gripper_deadband,
                        align_intervention_action=align_intervention_action,
                        joint_pose_slice=joint_pose_slice,
                        action_scale=intervention_action_scale,
                    )
                    demo_buffer.insert(transition)
        print_yellow(f"demo buffer size: {len(demo_buffer)}")
        print_yellow(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in natsorted(
                glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl"))
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        if buffer_type is ExplicitNextImageReplayBufferDataStore:
                            _require_configured_replay(transition, file, env.unwrapped.action_scale)
                        transition = _prepare_transition_for_replay(
                            transition,
                            setup_mode=config.setup_mode,
                            gripper_deadband=gripper_deadband,
                        )
                        replay_buffer.insert(transition)
            print_yellow(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        # 这里加载的是 actor 已按 replay schema 规范化后保存的数据。即使文件位于
        # demo_buffer/，也不等同于 --demo_path 的原始示范，故保持 gain=1 避免二次缩放。
        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in natsorted(
                glob.glob(os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl"))
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        if buffer_type is ExplicitNextImageReplayBufferDataStore:
                            _require_configured_replay(transition, file, env.unwrapped.action_scale)
                        transition = _prepare_transition_for_replay(
                            transition,
                            setup_mode=config.setup_mode,
                            gripper_deadband=gripper_deadband,
                            align_intervention_action=align_intervention_action,
                            joint_pose_slice=joint_pose_slice,
                            action_scale=intervention_action_scale,
                        )
                        demo_buffer.insert(transition)
            print_yellow(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        # learner loop
        print_yellow("starting learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        # 【Actor 模式】创建队列式数据存储（发送到学习器）
        data_store = QueuedDataStore(50000)  # the queue size on the actor
        intvn_data_store = QueuedDataStore(50000)

        # actor loop
        print_yellow("starting actor loop")
        try:
            actor(
                agent,
                data_store,
                intvn_data_store,
                env,
                sampling_rng,
            )
        finally:
            # RTC inference and keyboard listeners outlive a crashed Gym loop
            # unless explicitly closed.
            env.close()

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
