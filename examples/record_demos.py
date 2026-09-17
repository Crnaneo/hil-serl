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
    "启用视觉奖励分类器判定成功；关闭时在每个 DROID session 后人工标注。",
)

def _assert_images_valid(obs, label):
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim == 3:
            if value.size == 0 or int(value.max()) == 0:
                raise RuntimeError(f"{label}.{key} is an all-black image; aborting demo recording")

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
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0
    
    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        returns += rew
        transition_valid = bool(info.get("transition_valid", True))
        if transition_valid:
            # DROID obs_t.hil_action is a 6-D unscaled base-frame label.
            # The environment converts it once to the 7-D EEF replay action
            # (including gripper) in intervene_action. Save that command as-is.
            if info.get("hil_action_valid", False):
                actions = info["intervene_action"]
            else:
                actions = info.get(
                    "intervene_action", info.get("executed_policy_action", actions)
                )
            _assert_images_valid(obs, "observations")
            _assert_images_valid(next_obs, "next_observations")

            transition = copy.deepcopy(
                dict(
                    observations=obs,
                    actions=actions,
                    next_observations=next_obs,
                    rewards=rew,
                    masks=float(info.get("bootstrap_mask", 1.0 - done)),
                    dones=bool(done or info.get("bootstrap_mask") == 0.0),
                    infos=info,
                )
            )
            trajectory.append(transition)
        
        pbar.set_description(f"Return: {returns}")

        obs = next_obs
        if done:
            succeeded = bool(info.get("succeed", False))
            if not FLAGS.use_classifier:
                while True:
                    label = input(
                        "DROID demonstration outcome? [1=success, 0=discard]: "
                    ).strip()
                    if label in {"0", "1"}:
                        break
                succeeded = label == "1"

            if succeeded:
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
                source = "classifier" if FLAGS.use_classifier else "operator"
                print(
                    f"DROID session SUCCESS (by {source}), "
                    f"saved {len(trajectory)} transitions."
                )
            else:
                print("DROID session ended without success; trajectory discarded.")
            trajectory = []
            returns = 0

            if hasattr(env.unwrapped, "_read_state"):
                # Legacy robot bridge lifecycle.
                while env.unwrapped._read_state().get("mark", 0) != 0:
                    time.sleep(0.1)
                print("Move robot to start position, then press button to begin next episode.")
                while env.unwrapped._read_state().get("mark", 0) != 1:
                    time.sleep(0.1)
                while env.unwrapped._read_state().get("mark", 0) != 0:
                    time.sleep(0.1)
            else:
                print("[DROID] Waiting for the first observation of the next session...")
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
