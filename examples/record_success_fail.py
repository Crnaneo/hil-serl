import copy
import os
from tqdm import tqdm
import numpy as np
import pickle as pkl
import datetime
from absl import app, flags
from experiments.mappings import CONFIG_MAPPING

#训练奖励分类器用的代码，给一堆成功失败帧
FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 200, "Number of successful transistions to collect.")
flags.DEFINE_integer(
    "positive_tail_frames",
    10,
    "For a successful DROID session, label this many final valid frames positive.",
)


def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(
        fake_env=False,
        save_video=False,
        classifier=False,
        data_collection=True,
    )

    obs, _ = env.reset()
    successes = []
    failures = []
    trajectory = []
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    
    while len(successes) < success_needed:
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        transition_valid = bool(info.get("transition_valid", True))
        if transition_valid and "intervene_action" in info:
            actions = info["intervene_action"]

        if transition_valid:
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
            trajectory.append(transition)
        obs = next_obs

        if done or truncated:
            # The DROID policy observation currently exposes HIL state but no
            # success/failure outcome. Label the just-finished DROID session
            # explicitly; only its final frames are positive examples.
            while True:
                label = input(
                    "DROID session outcome? [1=success, 0=failure, s=skip]: "
                ).strip().lower()
                if label in {"1", "0", "s"}:
                    break
            if label == "1":
                remaining = success_needed - len(successes)
                tail_count = min(
                    len(trajectory), max(1, FLAGS.positive_tail_frames), remaining
                )
                tail = trajectory[-tail_count:] if tail_count else []
                negative_prefix = trajectory[:-tail_count] if tail_count else trajectory
                failures.extend(copy.deepcopy(negative_prefix))
                successes.extend(copy.deepcopy(tail))
                pbar.update(len(tail))
                print(
                    f"Added {len(tail)} positive final frames and "
                    f"{len(trajectory) - len(tail)} earlier negative frames."
                )
            elif label == "0":
                failures.extend(copy.deepcopy(trajectory))
                print(f"Added {len(trajectory)} negative frames.")
            else:
                print("Skipped session.")
            trajectory = []
            print("[DROID] Waiting for the first observation of the next session...")
            obs, _ = env.reset()

    if not os.path.exists("./classifier_data"):
        os.makedirs("./classifier_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./classifier_data/{FLAGS.exp_name}_{success_needed}_success_images_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(successes, f)
        print(f"saved {success_needed} successful transitions to {file_name}")

    file_name = f"./classifier_data/{FLAGS.exp_name}_failure_images_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(failures, f)
        print(f"saved {len(failures)} failure transitions to {file_name}")
        
if __name__ == "__main__":
    app.run(main)
