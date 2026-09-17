import copy
import os
from tqdm import tqdm
import numpy as np
import pickle as pkl
import datetime
import threading
from absl import app, flags
from experiments.mappings import CONFIG_MAPPING

#训练奖励分类器用的代码，给一堆成功失败帧
FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 200, "Number of successful transistions to collect.")


class CollectionPause:
    """Pause sample storage without blocking the DROID control loop."""

    def __init__(self):
        self.paused = threading.Event()

    def on_press(self, key):
        char = getattr(key, "char", None)
        if char == "1" and not self.paused.is_set():
            self.paused.set()
            tqdm.write("[采集已暂停] 不保存正/负样本，按 2 恢复采集。")
        elif char == "2" and self.paused.is_set():
            self.paused.clear()
            tqdm.write("[采集已恢复] 按 1 可再次暂停。")


def main(_):
    from experiments.demo.stdin_keyboard import select_keyboard_module

    keyboard = select_keyboard_module()

    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(
        fake_env=False,
        save_video=False,
        classifier=False,
        data_collection=True,
    )

    collection_pause = CollectionPause()
    listener = keyboard.Listener(on_press=collection_pause.on_press)
    listener.start()
    listener.wait()
    if getattr(keyboard, "IS_STDIN_KEYBOARD", False):
        print("[采集按键] 1=暂停保存样本，2=恢复采集；空格=成功；f=强制失败；复位后空格确认。")
    else:
        print("[采集按键] 1=暂停保存样本，2=恢复采集；空格/Shift/复位逻辑不变。")

    os.makedirs("./classifier_data", exist_ok=True)
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    def _dump(successes, failures, tag):
        """原子落盘一对 success/failure pkl，返回 (成功数, 失败数)。

        文件名保留 success/failure 关键字，train_reward_classifier.py 按
        "*success*.pkl" / "*failure*.pkl" 通配符批量加载。先写 .tmp 再
        os.replace：Ctrl-C 打断在半截也不会留下会被误加载的坏文件
        （*.pkl.tmp 不匹配加载通配符）。
        """
        n_succ, n_fail = len(successes), len(failures)
        if n_succ:
            file_name = (
                f"./classifier_data/{FLAGS.exp_name}_{tag}_success_images_{uuid}.pkl"
            )
            tmp_name = file_name + ".tmp"
            with open(tmp_name, "wb") as f:
                pkl.dump(successes, f)
            os.replace(tmp_name, file_name)
        if n_fail:
            file_name = (
                f"./classifier_data/{FLAGS.exp_name}_{tag}_failure_images_{uuid}.pkl"
            )
            tmp_name = file_name + ".tmp"
            with open(tmp_name, "wb") as f:
                pkl.dump(failures, f)
            os.replace(tmp_name, file_name)
        return n_succ, n_fail

    # 在 try 之前初始化：KeyboardInterrupt 落在任何位置都能安全补存
    successes = []
    failures = []
    total_success = 0
    total_failure = 0
    part_seq = 0
    pbar = None

    try:
        obs, _ = env.reset()
        success_needed = FLAGS.successes_needed
        pbar = tqdm(total=success_needed)

        while total_success < success_needed:
            actions = np.zeros(env.action_space.sample().shape)
            was_paused = collection_pause.paused.is_set()
            next_obs, rew, done, truncated, info = env.step(actions)
            transition_valid = bool(info.get("transition_valid", True))
            if transition_valid and "intervene_action" in info:
                actions = info["intervene_action"]

            # Keep consuming observations while paused. On resume, start with a
            # fresh step rather than saving a transition that began during pause.
            if (
                transition_valid
                and not was_paused
                and not collection_pause.paused.is_set()
            ):
                transition = copy.deepcopy(
                    dict(
                        observations=obs,
                        actions=actions,
                        next_observations=next_obs,
                        rewards=rew,
                        masks=float(info.get("bootstrap_mask", 1.0 - done)),
                        dones=bool(done or info.get("bootstrap_mask") == 0.0),
                    )
                )
                # Preserve the legacy per-frame labels: Space replaces reward=1.
                if info.get("reward", 0) == 1:
                    successes.append(transition)
                    total_success += 1
                    pbar.update(1)
                else:
                    failures.append(transition)
                    total_failure += 1
            elif transition_valid and info.get("reward", 0) == 1:
                # 空格信号已被 env 层消费且 episode 已被终止，但这一帧被暂停门
                # 丢弃：显式告警，否则操作者会以为成功已被计数。
                tqdm.write(
                    "[警告] 空格成功帧落在暂停区间被丢弃（未计数）。"
                    "请按 2 恢复采集后重新演示并标记成功。"
                )
            obs = next_obs

            # 失败计数与暂停状态挂到进度条：忘按 2 恢复、样本没在攒，
            # 第一时间可见，而不是结束后对着文件数猜。
            pbar.set_postfix(
                succ=total_success,
                fail=total_failure,
                pause="ON" if collection_pause.paused.is_set() else "off",
            )

            if done or truncated:
                # episode 边界即人工复位窗口（死时间）：把本 episode 攒下的样本
                # 增量落盘。此后崩溃/Ctrl-C 最多损失当前未结束的 episode。
                part_seq += 1
                n_succ, n_fail = _dump(successes, failures, f"part{part_seq:03d}")
                if n_succ or n_fail:
                    tqdm.write(
                        f"[落盘] part{part_seq:03d}: 成功 {n_succ} / 失败 {n_fail}，"
                        f"累计 {total_success} 成功 / {total_failure} 失败"
                    )
                successes, failures = [], []
                if total_success < success_needed:
                    obs, _ = env.reset()

        # 正常收尾：写出最后一段（最后一个 episode 未到边界结束的剩余帧）
        n_succ, n_fail = _dump(successes, failures, "final")
        print(
            f"saved {total_success} successful / {total_failure} failure transitions "
            f"to ./classifier_data/ (final segment: {n_succ} succ / {n_fail} fail)"
        )
    except KeyboardInterrupt:
        # Ctrl-C/中断：补写内存里尚未落盘的帧。旧版唯一落盘点在攒满
        # successes_needed 之后，长会话异常退出时已采集数据会整体丢失。
        n_succ, n_fail = _dump(successes, failures, "abort")
        print(
            f"[中断退出] 补存 {n_succ} 成功 / {n_fail} 失败帧；"
            f"本次运行累计 {total_success} 成功 / {total_failure} 失败，"
            f"已全部落盘 ./classifier_data/。"
        )
    finally:
        if pbar is not None:
            pbar.close()
        listener.stop()
        listener.join(timeout=1.0)
        env.close()

if __name__ == "__main__":
    app.run(main)
