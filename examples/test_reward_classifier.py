#!/usr/bin/env python3
"""
奖励分类器在线测试脚本（只读，不发动作）。

作用
----
启动后持续从 robot client（ws 8765，经 ws_bridge 中转）获取 state（主要是相机图像），
把每帧图像送入训练好的 reward classifier，并把
    [ 图像（左） | 成功概率 / 失败概率等文字（右） ]
拼成一张 PNG 存到输出目录，按分类器最终判定结果分到两个子目录：
    <out_dir>/success/   分类器判定成功（P(success) > threshold）
    <out_dir>/failure/   分类器判定失败

与训练/actor 链路的一致性
------------------------
观测构造完全复用 env 的真实链路，保证与 actor 推理时喂给分类器的张量逐位一致：
    CustomRobotEnv._read_state()  →  _construct_obs()   （JPEG 解码为 128x128 RGB uint8）
    → SERLObsWrapper.observation()                        （state 展平 + images 提到顶层）
    → post_stack_obs(obs, 1)                              （补 ChunkingWrapper 的 frame-stack 维）
判定阈值默认 0.85，与 experiments/demo/config.py 的 reward_func 保持一致。

注意：本脚本**不调用 env.step()**，因此不会给机器人发任何动作，只被动读状态。

用法
----
    # 先启动桥接： python examples/experiments/demo/ws_bridge.py
    python examples/test_reward_classifier.py --exp_name demo

    # 指定输出目录 / 阈值 / 采样频率 / 总帧数
    python examples/test_reward_classifier.py --exp_name demo \
        --output_dir classifier_test_out --threshold 0.85 --hz 2 --max_frames 200
"""

import datetime
import hashlib
import os
import time

import cv2
import gymnasium as gym
import jax
import numpy as np
from absl import app, flags

from serl_launcher.networks.reward_classifier import load_classifier_func
from serl_launcher.wrappers.chunking import post_stack_obs
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", "demo", "Name of experiment corresponding to folder.")
flags.DEFINE_string(
    "output_dir",
    "classifier_test_out",
    "可视化结果输出目录（内部再分 success/ 与 failure/ 两个子目录）。",
)
flags.DEFINE_string(
    "classifier_ckpt",
    None,
    "分类器 checkpoint 目录；默认用 examples/classifier_ckpt。",
)
flags.DEFINE_float("threshold", 0.85, "判定成功的概率阈值（与 config.reward_func 一致）。")
flags.DEFINE_float("hz", 5.0, "采样频率（每秒读取并判定多少帧）。")
flags.DEFINE_integer("max_frames", 0, "最多处理多少帧；0 表示一直跑到 Ctrl-C。")
flags.DEFINE_integer("save_every", 1, "每 N 帧存一张图（1=每帧都存）。")
flags.DEFINE_integer("img_scale", 3, "图像放大倍数（128 -> 128*scale）用于看清细节。")
flags.DEFINE_integer(
    "frozen_warn_frames",
    20,
    "某路相机连续 N 帧图像逐位相同就告警（画面冻结检测）；<=0 关闭。",
)


# ─────────────────────────────────────────────────────────────────────────────
# 冻结帧检测
# ─────────────────────────────────────────────────────────────────────────────
#
# 为什么需要：env 的 _valid_or_last_image() 只拦「全黑帧」（max==0），
# 相机卡住后如果一直回同一张**看起来正常**的图，它会原样放行。
# 而分类器对冻结帧会给出一个恒定 logit，导致输出全是 SUCCESS 或全是 FAILURE，
# 却看不出任何异常——必须在这一层显式检测。

class FrozenDetector:
    def __init__(self, keys):
        self._last_hash = {k: None for k in keys}
        self.repeat = {k: 0 for k in keys}   # 与上一帧相同的连续次数
        self._warned = {k: False for k in keys}

    def update(self, images: dict):
        for key, img in images.items():
            h = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()
            if h == self._last_hash[key]:
                self.repeat[key] += 1
            else:
                self.repeat[key] = 0
                self._warned[key] = False
            self._last_hash[key] = h

    def check_and_warn(self, threshold: int):
        """返回当前处于冻结状态的相机列表，并对每段冻结只告警一次。"""
        frozen = [k for k, n in self.repeat.items() if n >= threshold]
        for key in frozen:
            if not self._warned[key]:
                self._warned[key] = True
                print(
                    f"\n[!! FROZEN !!] 相机 '{key}' 已连续 {self.repeat[key] + 1} 帧"
                    f"图像逐位相同 —— 画面冻结，分类器结果不可信。\n"
                    f"              env 的黑帧保护只拦全黑帧，拦不住冻结帧；"
                    f"请检查机器人端该相机采集线程与 ws_bridge。\n"
                )
        return frozen


# ─────────────────────────────────────────────────────────────────────────────
# 可视化：左图右文
# ─────────────────────────────────────────────────────────────────────────────

TEXT_PANEL_W = 460
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_SUCCESS = (0, 200, 0)      # BGR 绿
COLOR_FAILURE = (0, 0, 220)      # BGR 红
COLOR_TEXT = (235, 235, 235)
COLOR_DIM = (150, 150, 150)


def _build_image_panel(images: dict, keys, scale: int) -> np.ndarray:
    """把各相机的 RGB 图横向拼接并放大，返回 BGR 画布（供 cv2.imwrite 直接写出）。

    keys 顺序即左右顺序；缺失的相机画一块深灰占位块，保证每张图的
    相机数量与位置恒定，便于事后逐帧对照。
    """
    tiles = []
    for key in keys:
        img = images.get(key)
        if img is None:
            # 该相机本帧缺失：占位块 + MISSING 标注，避免整张图布局错位
            tile = np.full((128 * scale, 128 * scale, 3), 45, dtype=np.uint8)
            cv2.putText(tile, f"{key}: MISSING", (10, 128 * scale // 2),
                        FONT, 0.7, COLOR_FAILURE, 2, cv2.LINE_AA)
            tiles.append(tile)
            continue
        bgr = np.ascontiguousarray(np.asarray(img)[..., ::-1])   # RGB -> BGR
        h, w = bgr.shape[:2]
        bgr = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        # 相机名标在左上角（先描黑边再写白字，浅色背景下也看得清）
        cv2.putText(bgr, key, (6, 20), FONT, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(bgr, key, (6, 20), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(bgr)
    return np.concatenate(tiles, axis=1)


def _build_text_panel(height: int, lines, prob: float, success: bool) -> np.ndarray:
    """右侧文字面板：逐行文字 + 一根概率条。"""
    panel = np.full((height, TEXT_PANEL_W, 3), 30, dtype=np.uint8)

    y = 34
    for text, scale, color, thickness in lines:
        cv2.putText(panel, text, (16, y), FONT, scale, color, thickness, cv2.LINE_AA)
        y += int(30 * max(scale, 0.55) / 0.55)

    # ── 概率条：绿色部分长度 = P(success)，竖线标出阈值 ──
    bar_y = min(height - 46, y + 14)
    bar_x0, bar_x1 = 16, TEXT_PANEL_W - 16
    bar_h = 22
    cv2.rectangle(panel, (bar_x0, bar_y), (bar_x1, bar_y + bar_h), (70, 70, 70), -1)
    fill = int((bar_x1 - bar_x0) * float(np.clip(prob, 0.0, 1.0)))
    if fill > 0:
        cv2.rectangle(
            panel,
            (bar_x0, bar_y),
            (bar_x0 + fill, bar_y + bar_h),
            COLOR_SUCCESS if success else COLOR_FAILURE,
            -1,
        )
    thr_x = bar_x0 + int((bar_x1 - bar_x0) * float(np.clip(FLAGS.threshold, 0.0, 1.0)))
    cv2.line(panel, (thr_x, bar_y - 4), (thr_x, bar_y + bar_h + 4), (255, 255, 255), 1)
    cv2.putText(
        panel, "0.0", (bar_x0, bar_y + bar_h + 20), FONT, 0.4, COLOR_DIM, 1, cv2.LINE_AA
    )
    cv2.putText(
        panel, "1.0", (bar_x1 - 22, bar_y + bar_h + 20), FONT, 0.4, COLOR_DIM, 1,
        cv2.LINE_AA,
    )
    return panel


def render_frame(images, keys, info: dict) -> np.ndarray:
    """生成 [图像 | 文字] 的整张 BGR 画布。keys 为要画出的相机（含头部与腕部）。"""
    left = _build_image_panel(images, keys, FLAGS.img_scale)
    prob = info["prob_success"]
    success = info["success"]

    lines = [
        ("SUCCESS" if success else "FAILURE", 1.0, COLOR_SUCCESS if success else COLOR_FAILURE, 2),
        (f"P(success) = {prob:.4f}", 0.62, COLOR_SUCCESS, 1),
        (f"P(failure) = {1.0 - prob:.4f}", 0.62, COLOR_FAILURE, 1),
        (f"threshold  = {FLAGS.threshold:.2f}", 0.55, COLOR_DIM, 1),
        (f"logit      = {info['logit']:+.4f}", 0.55, COLOR_TEXT, 1),
        (f"frame      = {info['frame']}", 0.55, COLOR_TEXT, 1),
        (f"time       = {info['timestamp']}", 0.5, COLOR_DIM, 1),
        (f"mark       = {info['mark']}", 0.5, COLOR_DIM, 1),
        (f"reward     = {info['reward']}", 0.5, COLOR_DIM, 1),
        (f"follow     = {info['follow_mode']}", 0.5, COLOR_DIM, 1),
        (f"infer_ms   = {info['infer_ms']:.1f}", 0.5, COLOR_DIM, 1),
        (f"cams       = {','.join(info['cam_keys'])}", 0.5, COLOR_DIM, 1),
    ]
    if info.get("frozen"):
        lines.append(
            (f"FROZEN CAM: {','.join(info['frozen'])}", 0.6, COLOR_FAILURE, 2)
        )

    height = max(left.shape[0], 340)
    if left.shape[0] < height:  # 图不够高时补黑边，保证左右等高
        pad = np.zeros((height - left.shape[0], left.shape[1], 3), dtype=np.uint8)
        left = np.concatenate([left, pad], axis=0)
    right = _build_text_panel(height, lines, prob, success)
    return np.concatenate([left, right], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# 工具
# ─────────────────────────────────────────────────────────────────────────────

def _find_wrapper(env, cls):
    """在 gym wrapper 链上找到指定类型的那一层。"""
    while isinstance(env, gym.Wrapper):
        if isinstance(env, cls):
            return env
        env = env.env
    return None


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-x)))


def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    # 复用真实环境链路（但只读状态，不 step）。classifier=False：奖励由本脚本自己算。
    env = config.get_environment(fake_env=False, save_video=False, classifier=False)
    base_env = env.unwrapped                       # CustomRobotEnv
    obs_wrapper = _find_wrapper(env, SERLObsWrapper)
    assert obs_wrapper is not None, "未在 wrapper 链上找到 SERLObsWrapper"

    ckpt_path = FLAGS.classifier_ckpt or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "classifier_ckpt")
    )
    assert os.path.exists(ckpt_path), f"分类器 checkpoint 目录不存在: {ckpt_path}"

    # 要画到图里的相机：取 env 的全部相机（head + wrist），而不是仅 classifier_keys。
    # 两者当前一致，但将来若分类器只用单路图，可视化仍能保留完整现场。
    render_keys = list(
        getattr(config, "image_keys", None)
        or base_env.camera_mapping.keys()
    )
    # 把 classifier 用到的相机排在前面，其余相机追在后面，保证左右顺序稳定
    render_keys = [k for k in config.classifier_keys if k in render_keys] + [
        k for k in render_keys if k not in config.classifier_keys
    ]

    print(f"[TEST] 加载分类器 checkpoint: {ckpt_path}")
    print(f"[TEST] classifier_keys = {config.classifier_keys}, threshold = {FLAGS.threshold}")
    print(f"[TEST] 图片将同时包含相机: {render_keys}")

    classifier_func = load_classifier_func(
        key=jax.random.PRNGKey(0),
        sample=env.observation_space.sample(),
        image_keys=config.classifier_keys,
        checkpoint_path=ckpt_path,
    )

    out_root = os.path.abspath(FLAGS.output_dir)
    dirs = {
        True: os.path.join(out_root, "success"),
        False: os.path.join(out_root, "failure"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    print(f"[TEST] 输出目录: {out_root}/(success|failure)")

    # 第一帧等两路相机都出非黑帧，避免用黑图去测分类器
    print("[TEST] 等待相机出图...")
    data = base_env._read_state_until_cameras_ready(
        consecutive=base_env.camera_ready_consecutive
    )
    print("[TEST] 相机就绪，开始持续判定（Ctrl-C 结束）")

    period = 1.0 / FLAGS.hz if FLAGS.hz > 0 else 0.0
    counts = {True: 0, False: 0}
    frame = 0
    detector = FrozenDetector(render_keys)
    frozen_frames = 0

    try:
        while FLAGS.max_frames <= 0 or frame < FLAGS.max_frames:
            loop_start = time.time()
            frame += 1

            raw_obs = base_env._construct_obs(data)          # {"state":..., "images":...}
            # 与 actor 完全一致的观测变换：展平 state + 提图像 + 补 frame-stack 维
            obs = post_stack_obs(obs_wrapper.observation(raw_obs), obs_horizon=1)

            # 冻结帧检测：相机卡住时分类器会给出恒定结果，必须先排除这种情况。
            # 覆盖所有要画出的相机，而不只是分类器用到的那几路。
            frozen = []
            if FLAGS.frozen_warn_frames > 0:
                detector.update(
                    {
                        k: raw_obs["images"][k]
                        for k in render_keys
                        if k in raw_obs["images"]
                    }
                )
                frozen = detector.check_and_warn(FLAGS.frozen_warn_frames)
                if frozen:
                    frozen_frames += 1

            t0 = time.time()
            logit = float(np.asarray(classifier_func(obs)).reshape(-1)[0])
            infer_ms = (time.time() - t0) * 1000.0
            prob = _sigmoid(logit)
            success = prob > FLAGS.threshold
            counts[success] += 1

            now = datetime.datetime.now()
            info = {
                "frame": frame,
                "timestamp": now.strftime("%H:%M:%S.%f")[:-3],
                "logit": logit,
                "prob_success": prob,
                "success": success,
                "infer_ms": infer_ms,
                "mark": int(data.get("mark", 0)),
                "reward": int(data.get("reward", 0)),
                "follow_mode": data.get("follow_mode", "n/a"),
                "frozen": frozen,
                "cam_keys": render_keys,
            }

            print(
                f"[{info['timestamp']}] frame={frame:5d}  logit={logit:+8.4f}  "
                f"P(succ)={prob:.4f}  P(fail)={1 - prob:.4f}  "
                f"-> {'SUCCESS' if success else 'FAILURE'}  "
                f"(mark={info['mark']}, reward={info['reward']}, infer={infer_ms:.1f}ms)"
                + (f"  [FROZEN:{','.join(frozen)}]" if frozen else "")
            )

            if FLAGS.save_every > 0 and frame % FLAGS.save_every == 0:
                canvas = render_frame(raw_obs["images"], render_keys, info)
                fname = (
                    f"{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
                    f"_f{frame:06d}_p{prob:.3f}.png"
                )
                cv2.imwrite(os.path.join(dirs[success], fname), canvas)

            # 控频后再读下一帧状态
            if period > 0:
                time.sleep(max(0.0, period - (time.time() - loop_start)))
            data = base_env._read_state()

    except KeyboardInterrupt:
        print("\n[TEST] 收到 Ctrl-C，停止。")
    finally:
        total = counts[True] + counts[False]
        print("=" * 60)
        print(f"[TEST] 共处理 {total} 帧")
        print(f"[TEST]   判定成功: {counts[True]}  -> {dirs[True]}")
        print(f"[TEST]   判定失败: {counts[False]} -> {dirs[False]}")
        if frozen_frames:
            print(
                f"[TEST]   ⚠️  其中 {frozen_frames} 帧存在相机画面冻结，"
                f"这些帧的判定结果不可信"
            )
        print("=" * 60)
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    app.run(main)
