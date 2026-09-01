import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time

from experiments.mappings import CONFIG_MAPPING

#人类数据的录制（训练机器人要用的，录制成功轨迹）

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_boolean(
    "use_classifier",
    True,
    "启用视觉奖励分类器判定成功（与人工 reward=1 为或关系）。"
    "首次采集、分类器尚未训练时可传 --nouse_classifier 关闭。",
)

def _assert_images_valid(obs, label):
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim == 3:
            if value.size == 0 or int(value.max()) == 0:
                raise RuntimeError(f"{label}.{key} is an all-black image; aborting demo recording")

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    # 成功判定：奖励分类器 或 人工 reward=1（二者任一成立即算成功）
    # mark：运行中按下会强制失败；episode 结束后再次按下用于复位确认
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
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0
    
    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]
        _assert_images_valid(obs, "observations")
        _assert_images_valid(next_obs, "next_observations")

        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        trajectory.append(transition)
        
        pbar.set_description(f"Return: {returns}")

        obs = next_obs
        if done:  # SignalTerminationWrapper 已处理 reward==1(成功)/mark==1(强制失败)/超时/分类器成功
            # 成功判据：succeed=True 表示 reward==1 或分类器成功；mark==1 时 succeed=False
            if info.get("succeed", False):
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
                src = "reward" if info.get("reward", 0) == 1 else "classifier"
                print(f"Episode SUCCESS (by {src}), saved {len(trajectory)} transitions.")
            elif info.get("mark", 0) == 1:
                print("Episode FORCE FAILED (by mark), trajectory discarded.")
            else:
                print("Episode ended without success, trajectory discarded.")
            trajectory = []
            returns = 0

            # 等待 mark 复位确认
            # mark==1 触发强制失败时按钮仍按下，需先等释放；
            # reward==1 / 分类器成功 / 超时时 mark 通常为 0，等待会立即通过。
            while env.unwrapped._read_state().get("mark", 0) != 0:
                time.sleep(0.1)
            # 等待 mark 1→0 信号（按下再释放）表示准备好开始下一轮
            print("Move robot to start position, then press button to begin next episode.")
            # 等待 mark=1（按下）
            while True:
                data = env.unwrapped._read_state()
                if data.get("mark", 0) == 1:
                    break
                time.sleep(0.1)
            # 等待 mark=0（释放）
            while True:
                data = env.unwrapped._read_state()
                if data.get("mark", 0) == 0:
                    break
                time.sleep(0.1)

            print("Starting next episode...")
            obs, info = env.reset()
            
    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./demo_data/{FLAGS.exp_name}_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_needed} demos to {file_name}")

if __name__ == "__main__":
    app.run(main)
