import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags

from experiments.mappings import CONFIG_MAPPING
from experiments.demo.droid_env import EEF_CONTROL_PROTOCOL, require_replay_action_scale
from experiments.demo.two_frame_replay import TwoFrameReplay
from experiments.demo.droid_rtc_env import require_rtc_replay

#人类数据的录制（训练机器人要用的，录制成功轨迹）

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_boolean(
    "use_classifier",
    True,
    "启用视觉奖励分类器判定成功（与空格成功信号为或关系）；Shift 强制失败。",
)
flags.DEFINE_boolean(
    "load_cache",
    False,
    "启动时从本地缓存恢复已采集的演示数据继续采集（用于崩溃/中断后恢复）；"
    "默认不加载。整批演示正式保存到 demo_data 后缓存自动清空。",
)

def _assert_images_valid(obs, label):
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim in (3, 4):
            if value.size == 0 or int(value.max()) == 0:
                raise RuntimeError(f"{label}.{key} is an all-black image; aborting demo recording")


def _cache_path():
    # 扩展名不用 .pkl：train_bc.py 会 glob demo_data/*.pkl 直接当训练数据加载
    return f"./demo_data/{FLAGS.exp_name}_resume_cache.cache"


def _save_cache(transitions, success_count):
    """把已正式入库的累计演示数据写入缓存（原子替换，防写一半损坏）。"""
    path = _cache_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(
        exp_name=FLAGS.exp_name,
        success_count=success_count,
        transitions=transitions,
        updated_at=datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    )
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        pkl.dump(payload, f)
    os.replace(tmp_path, path)


def _load_cache():
    path = _cache_path()
    if not os.path.exists(path):
        print(f"[缓存] 未找到 {path}，从零开始采集。")
        return [], 0
    with open(path, "rb") as f:
        payload = pkl.load(f)
    if payload.get("exp_name") != FLAGS.exp_name:
        print(f"[缓存] 实验名不匹配（缓存为 {payload.get('exp_name')}），忽略缓存。")
        return [], 0
    print(
        f"[缓存] 从 {path} 恢复：{payload['success_count']} 条成功轨迹、"
        f"{len(payload['transitions'])} 条 transitions"
        f"（更新于 {payload.get('updated_at')}）。"
    )
    return payload["transitions"], int(payload["success_count"])


def _clear_cache():
    path = _cache_path()
    removed = False
    for p in (path, path + ".tmp"):
        if os.path.exists(p):
            os.remove(p)
            removed = True
    if removed:
        print("[缓存] 整批演示已正式保存，缓存已清空。")

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(
        fake_env=False,
        save_video=False,
        classifier=FLAGS.use_classifier,
        data_collection=True,
    )
    
    obs, info = env.reset()
    print("Reset done")
    transitions = []
    success_count = 0
    if FLAGS.load_cache:
        transitions, success_count = _load_cache()
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, initial=success_count)
    trajectory = []
    returns = 0
    empty_heartbeats = 0
    two_frame_replay = (
        TwoFrameReplay(config.discount)
        if getattr(config, "DROID_REPLAY_OBSERVATION_DELAY_STEPS", 1) == 2
        else None
    )
    if two_frame_replay is not None:
        for transition in transitions:
            if (transition.get("infos") or {}).get("replay_observation_delay_steps") != 2:
                raise ValueError("Existing demo cache contains one-frame data; start without --load_cache")
            require_replay_action_scale(transition, env.unwrapped.action_scale, "demo cache")
    if getattr(config, "DROID_RTC_ENABLED", False):
        for transition in transitions:
            require_rtc_replay(transition, "demo cache")
    
    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        returns += rew
        if two_frame_replay is not None and info.get("eef_control_protocol") != EEF_CONTROL_PROTOCOL:
            raise ValueError("Two-frame demo recording requires the DROID v3 EEF control protocol")
        transition_valid = bool(info.get("transition_valid", True))
        replay_obs = info.pop("replay_observations", obs)
        if transition_valid:
            # DROID obs_t.hil_action is a 6-D normalized base-frame label.
            # The environment rotates/rescales it once to the 7-D EEF replay action
            # (including gripper) in intervene_action. Save that command as-is.
            if info.get("hil_action_valid", False):
                actions = info["intervene_action"]
            else:
                actions = info.get("intervene_action", info.get(
                    "replay_action", info.get("executed_policy_action", actions)))
            current = dict(
                observations=replay_obs,
                actions=np.asarray(actions).copy(),
                next_observations=next_obs,
                rewards=rew,
                masks=float(info.get("bootstrap_mask", 1.0 - done)),
                dones=bool(done or truncated or info.get("bootstrap_mask") == 0.0),
                infos=info.copy(),
            )
            transition = (
                two_frame_replay.push(current)
                if two_frame_replay is not None and info.get("eef_control_protocol") == EEF_CONTROL_PROTOCOL
                else current
            )
            if transition is not None:
                _assert_images_valid(transition["observations"], "observations")
                _assert_images_valid(transition["next_observations"], "next_observations")
                trajectory.append(copy.deepcopy(transition))
        elif two_frame_replay is not None:
            two_frame_replay.reset()
        
        pbar.set_description(f"Return: {returns}")
        pbar.set_postfix_str(f"valid samples: {len(trajectory)}")
        if not transition_valid and not trajectory and getattr(config, "DROID_RTC_ENABLED", False):
            empty_heartbeats += 1
            if empty_heartbeats % 50 == 0:
                print("\n[Demos] No valid execution samples yet. Space cannot save an empty trajectory; "
                      "the classifier waits for valid execution feedback. "
                      f"RTC feedback: {info.get('rtc_feedback', {})}", flush=True)

        obs = next_obs
        if done or truncated:
            if two_frame_replay is not None:
                two_frame_replay.reset()
            succeeded = bool(info.get("succeed", False))

            if succeeded and trajectory:
                if not transition_valid:
                    # A Space tap can arrive between executed-command events.
                    # Record the episode outcome on its last real transition;
                    # do not invent a heartbeat action or replace its images.
                    last = trajectory[-1]
                    last.update(rewards=rew, masks=0.0, dones=True)
                    last["infos"].update(succeed=True, terminal_signal_on_heartbeat=True,
                        termination_reason=info.get("termination_reason", "manual_reward"))
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
                source = "space key" if info.get("reward", 0) == 1 else "classifier"
                print(
                    f"DROID session SUCCESS (by {source}), "
                    f"saved {len(trajectory)} transitions."
                )
                # 每轮成功轨迹正式入库后刷新缓存，写入耗时由复位窗口吸收
                _save_cache(transitions, success_count)
            else:
                print("DROID session has no complete successful trajectory; discarded. "
                      f"success_signal={succeeded}, valid_samples={len(trajectory)}, "
                      f"RTC feedback={info.get('rtc_feedback', {})}")
            trajectory = []
            returns = 0
            empty_heartbeats = 0

            if success_count < success_needed:
                # KeyboardSignalWrapper waits for a fresh Space press/release.
                obs, info = env.reset()
            
    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./demo_data/{FLAGS.exp_name}_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_count} demos to {file_name}")
    pbar.close()
    _clear_cache()
    env.close()

if __name__ == "__main__":
    app.run(main)
