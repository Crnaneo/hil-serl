# =============================================================================
# 【缓冲区数据存储模块】data_store.py
# 文件功能：
#   将 Replay Buffer 与 agentlace 的 DataStoreBase 进行多重继承封装，
#   实现线程安全的缓冲区数据存储对象。
#
# 关键设计：
#   - 学习器端：注册到 TrainerServer，由 agentlace 在后台线程中接收 Actor 发来的 transition
#   - Actor 端： QueuedDataStore 作为发送队列，通过网络将数据发送到学习器
#
# 缓冲区角色：
#   【智能体自主策略缓冲区】ReplayBufferDataStore / MemoryEfficientReplayBufferDataStore
#     名称: actor_env buffer (replay_buffer)
#     内容: 智能体自主动作和人类干预期间一起收集的所有 transition
#   【人类干预缓冲区】MemoryEfficientReplayBufferDataStore
#     名称: actor_env_intvn buffer (demo_buffer)
#     内容: 人类示范数据 + Actor 运行期间的人类干预 transition
# =============================================================================
from threading import Lock
from typing import Union, Iterable

import gymnasium as gym
import jax
from serl_launcher.data.replay_buffer import ReplayBuffer
from serl_launcher.data.memory_efficient_replay_buffer import (
    MemoryEfficientReplayBuffer,
)
from serl_launcher.data.explicit_next_image_replay_buffer import ExplicitNextImageReplayBuffer

from agentlace.data.data_store import DataStoreBase


class ReplayBufferDataStore(ReplayBuffer, DataStoreBase):
    """
    【缓冲区 - 线程安全的标准 Replay Buffer 数据存储对象】
    功能：将 ReplayBuffer 与 agentlace.DataStoreBase 多重继承，
          使其可以被注册到 TrainerServer 上，由网络层自动接收 Actor 数据。
    线程安全：通过互斥锁保护 insert 和 sample 操作。
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
    ):
        ReplayBuffer.__init__(self, observation_space, action_space, capacity)
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()  # 线程安全锁
        self.num_inserted = 0  # 累计插入数，不受 capacity 截断（len() 满后不再增长）

    # ensure thread safety
    def insert(self, *args, **kwargs):
        """Thread-safe insert：将一个 transition 写入缓冲区（互斥锁保护）。"""
        with self._lock:
            super(ReplayBufferDataStore, self).insert(*args, **kwargs)
            self.num_inserted += 1

    # ensure thread safety
    def sample(self, *args, **kwargs):
        """Thread-safe sample：从缓冲区随机采样 batch（互斥锁保护）。"""
        with self._lock:
            return super(ReplayBufferDataStore, self).sample(*args, **kwargs)

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        """DataStoreBase 接口：返回当前插入指针（用于 agentlace 增量同步）。"""
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        raise NotImplementedError  # TODO


class MemoryEfficientReplayBufferDataStore(MemoryEfficientReplayBuffer, DataStoreBase):
    """
    【★ 缓冲区 - 内存高效图像缓冲区数据存储对象】
    功能：将 MemoryEfficientReplayBuffer 与 agentlace.DataStoreBase 多重继承，
          是 HIL-SERL 中学习器端实际使用的缓冲区类型。
    在训练过程中的两个实例：
      1. 【在线缓冲区】(replay_buffer / actor_env)：
            存储智能体自主 + 人类干预期间所有 transition
      2. 【人类干预缓冲区】(demo_buffer / actor_env_intvn)：
            存储事先收集的人类示范 + Actor 运行时的人类干预 transition
    线程安全：通过互斥锁保护 insert 和 sample。
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        image_keys: Iterable[str] = ("image",),
        **kwargs,
    ):
        MemoryEfficientReplayBuffer.__init__(
            self, observation_space, action_space, capacity, pixel_keys=image_keys, **kwargs
        )
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()  # 线程安全锁
        self.num_inserted = 0  # 累计插入数，不受 capacity 截断（len() 满后不再增长）

    # ensure thread safety
    def insert(self, *args, **kwargs):
        """
        Thread-safe insert：将一个 transition 写入缓冲区。
        学习器后台线程通过 agentlace 接收到数据后调用此方法。
        """
        with self._lock:
            super(MemoryEfficientReplayBufferDataStore, self).insert(*args, **kwargs)
            self.num_inserted += 1

    # ensure thread safety
    def sample(self, *args, **kwargs):
        """
        Thread-safe sample：学习器训练循环中采样 batch。
        与后台接收线程并发运行，锁保证数据一致性。
        """
        with self._lock:
            return super(MemoryEfficientReplayBufferDataStore, self).sample(
                *args, **kwargs
            )

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        """DataStoreBase 接口：返回当前插入指针。"""
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        raise NotImplementedError  # TODO


class ExplicitNextImageReplayBufferDataStore(ExplicitNextImageReplayBuffer, DataStoreBase):
    """Thread-safe replay for delayed observations and sparse HIL demos."""

    def __init__(self, observation_space, action_space, capacity, image_keys,
                 include_grasp_penalty=False):
        ExplicitNextImageReplayBuffer.__init__(
            self, observation_space, action_space, capacity, image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()
        self.num_inserted = 0  # Monotonic; len() stops growing at capacity.

    def insert(self, *args, **kwargs):
        with self._lock:
            result = super().insert(*args, **kwargs)
            self.num_inserted += 1
            return result

    def sample(self, *args, **kwargs):
        with self._lock:
            return super().sample(*args, **kwargs)

    def latest_data_id(self):
        return self._insert_index

    def get_latest_data(self, from_id: int):
        raise NotImplementedError


def populate_data_store(
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    工具函数：将示范数据加载到数据存储对象中。
    从 pkl 文件读取人类示范/干预的 transitions，写入到 demo_buffer 或 replay_buffer。
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                data_store.insert(transition)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store


def populate_data_store_with_z_axis_only(
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    工具函数：将示范数据加载到数据存储对象，但只保留 z 轴笛卡尔坐标。
    用于只需要 z 轴信息的任务（通过移除 x/y 坐标来简化状态空间）。
    This will remove the x and y cartesian coordinates from the state.
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                tmp = deepcopy(transition)
                # 只保留 z 轴坐标（移除 x/y）
                tmp["observations"]["state"] = np.concatenate(
                    (
                        tmp["observations"]["state"][:, :4],
                        tmp["observations"]["state"][:, 6][None, ...],
                        tmp["observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                tmp["next_observations"]["state"] = np.concatenate(
                    (
                        tmp["next_observations"]["state"][:, :4],
                        tmp["next_observations"]["state"][:, 6][None, ...],
                        tmp["next_observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                data_store.insert(tmp)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store
