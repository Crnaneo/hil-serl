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
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import pickle as pkl
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS

# ---- 命令行参数定义 ----
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")   # 学习器模式
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")     # Actor 模式
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


# ---- JAX 设备配置（支持多 GPU）----
devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)  # 将模型复制到所有设备


def print_green(x):
    """\u8f93出绿色定制控制台日志。"""
    return print("\033[92m {}\033[00m".format(x))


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
    if FLAGS.eval_checkpoint_step:#评估模式
        success_counter = 0
        time_list = []

        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    argmax=False,#选择随机采样动作（评估时是否要使用？）
                    seed=key
                )
                actions = np.asarray(jax.device_get(actions))

                next_obs, reward, done, truncated, info = env.step(actions)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)

                    success_counter += reward
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit
    
    # ---- 可选：从检查点恢复起始步（断点续训）----
    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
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
    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)#策略更新回调

    transitions = []       # 待保存的在线 transition 列表
    demo_transitions = []  # 待保存的人类干预 transition 列表

    obs, _ = env.reset()
    done = False

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False  # 当前步是否已干预
    intervention_count = 0      # episode 内干预次数
    intervention_steps = 0      # episode 内干预步数

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                # 在随机探索阶段，地扩入随机动作
                actions = env.action_space.sample()#最开始保证随机的均匀性 能随机探索（但实际执行的时候有演示数据 会跳过这里）
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                # 策略网络采样动作
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    argmax=False,
                )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):

            next_obs, reward, done, truncated, info = env.step(actions) #在执行更新的时候会检测有没有人类干预
            #这一步底下具体做了什么 控制链路
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right") #清除spacemouse的多余数据

            # 【人类干预处理】检查是否有干预动作
            # FrankaEnv 的 wrapper 会将人类动作写入 info["intervene_action"]
            if "intervene_action" in info:
                actions = info.pop("intervene_action")  # 用人类动作覆盖智能体动作
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False

            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty']= info['grasp_penalty']
            # 【写入在线缓冲区】所有 transition（包括干预和自主）写入 actor_env buffer
            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))
            if already_intervened:
                # 【写入人类干预缓冲区】仅干预 transition 写入 actor_env_intvn buffer
                intvn_data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            if done or truncated:#结束的收尾
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}  # send stats to the learner to log， 给日志写干预数据
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0#重置参数
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
                obs, _ = env.reset()

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:#给缓冲区写数据
            # dump to pickle file
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(buffer_path):
                os.makedirs(buffer_path)
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(transitions, f)
                transitions = []
            with open(
                os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
            ) as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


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
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)))[11:])
        + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
    )
    step = start_step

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

    # 将初始策略网络参数发布给 Actor
    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    # 【RLPD 核心】创建 50/50 采样迭代器：一半在线 + 一半示范
    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,  # 全部 batch 的一半来自在线交互
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,  # 全部 batch 的一半来自示范数据
            "pack_obs_and_next_obs": True,
        },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()
    
    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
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

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            # 定期保存策略检查点
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100
            )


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

    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        )[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        """创建内存高效在线缓冲区和 WandB 日志记录器。"""
        replay_buffer = MemoryEfficientReplayBufferDataStore(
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
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )

        assert FLAGS.demo_path is not None
        # 预载人类示范数据到 demo_buffer（最开始的预存储）
        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                        transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                    demo_buffer.insert(transition)
        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        # learner loop
        print_green("starting learner loop")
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
        print_green("starting actor loop")
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            sampling_rng,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
