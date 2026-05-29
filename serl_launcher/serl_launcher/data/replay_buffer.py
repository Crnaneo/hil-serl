# =============================================================================
# 【缓冲区基类模块】replay_buffer.py
# 文件功能：
#   实现通用的环形 Replay Buffer，供学习器和 Actor 使用。
#   在 HIL-SERL 中，缓冲区分为两种角色：
#     1.【在线缓冲区】(online replay buffer / actor_env buffer)：
#        存储智能体自主和人类干预期间产生的所有 transition。
#     2.【示范/干预缓冲区】(demo buffer / actor_env_intvn buffer)：
#        存储人类示范和人类干预纠故的 transition（用于 RLPD 50/50 采样）。
# =============================================================================
import collections
from typing import Any, Iterator, Optional, Sequence, Tuple, Union

import gymnasium as gym
import jax
import numpy as np
from serl_launcher.data.dataset import Dataset, DatasetDict


def _init_replay_dict(
    obs_space: gym.Space, capacity: int
) -> Union[np.ndarray, DatasetDict]:
    """
    根据 Gymnasium 观测空间递归地初始化 numpy 数组字典。
    - Box 空间 -> 预分配对应形状的 numpy 数组
    - Dict 空间 -> 递归初始化字典
    """
    if isinstance(obs_space, gym.spaces.Box):
        return np.empty((capacity, *obs_space.shape), dtype=obs_space.dtype)
    elif isinstance(obs_space, gym.spaces.Dict):
        data_dict = {}
        for k, v in obs_space.spaces.items():
            data_dict[k] = _init_replay_dict(v, capacity)
        return data_dict
    else:
        raise TypeError()


def _insert_recursively(
    dataset_dict: DatasetDict, data_dict: DatasetDict, insert_index: int
):
    """
    递归地将 data_dict 的内容插入到 dataset_dict 的指定位置。
    支持嵌套字典结构（如 observations.images.wrist_1）。
    """
    if isinstance(dataset_dict, np.ndarray):
        dataset_dict[insert_index] = data_dict
    elif isinstance(dataset_dict, dict):
        for k in dataset_dict.keys():
            _insert_recursively(dataset_dict[k], data_dict[k], insert_index)
    else:
        raise TypeError()


class ReplayBuffer(Dataset):
    """
    【缓冲区 - 通用环形 Replay Buffer】
    功能：以环形缓冲区方式存储 (s, a, r, s', done) 的 transition 数据。
    支持额外字段：
      - include_next_actions: 存储下一步动作（用于 HG-DAgger）
      - include_label: 存储标签（用于奖励分类器训练）
      - include_grasp_penalty: 存储抓取惩罚（用于 Hybrid SAC）
    在 HIL-SERL 中的使用：
      - 子类 MemoryEfficientReplayBuffer 被包装为实际使用的数据存储对象
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        next_observation_space: Optional[gym.Space] = None,
        include_next_actions: Optional[bool] = False,
        include_label: Optional[bool] = False,
        include_grasp_penalty: Optional[bool] = False,
    ):
        if next_observation_space is None:
            next_observation_space = observation_space

        # 根据观测空间预分配所有字段的 numpy 数组
        observation_data = _init_replay_dict(observation_space, capacity)
        next_observation_data = _init_replay_dict(next_observation_space, capacity)
        dataset_dict = dict(
            observations=observation_data,
            next_observations=next_observation_data,
            actions=np.empty((capacity, *action_space.shape), dtype=action_space.dtype),
            rewards=np.empty((capacity,), dtype=np.float32),
            masks=np.empty((capacity,), dtype=np.float32),  # 1-done
            dones=np.empty((capacity,), dtype=bool),
        )

        # 可选字段：下一步动作和是否为人类干预
        if include_next_actions:
            dataset_dict['next_actions'] = np.empty((capacity, *action_space.shape), dtype=action_space.dtype)
            dataset_dict['next_intvn'] = np.empty((capacity,), dtype=bool)

        # 可选字段：奖励分类器训练所用标签
        if include_label:
            dataset_dict['labels'] = np.empty((capacity,), dtype=int)

        # 可选字段：抓取惩罚（Hybrid SAC 用）
        if include_grasp_penalty:
            dataset_dict['grasp_penalty'] = np.empty((capacity,), dtype=np.float32)

        super().__init__(dataset_dict)

        self._size = 0             # 当前已插入的数据量
        self._capacity = capacity  # 缓冲区容量
        self._insert_index = 0     # 环形指针，指向下一个插入位置

    def __len__(self) -> int:
        return self._size

    def insert(self, data_dict: DatasetDict):
        """向缓冲区插入一个 transition，环形覆盖旧数据。"""
        _insert_recursively(self.dataset_dict, data_dict, self._insert_index)
        # 环形指针自增
        self._insert_index = (self._insert_index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def get_iterator(self, queue_size: int = 2, sample_args: dict = {}, device=None):
        """
        返回一个无限次的数据迭代器，预取式发送到设备。
        用于学习器训练循环中连续采样 batch。
        See https://flax.readthedocs.io/en/latest/_modules/flax/jax_utils.html#prefetch_to_device
        queue_size = 2 should be ok for one GPU.
        """
        # See https://flax.readthedocs.io/en/latest/_modules/flax/jax_utils.html#prefetch_to_device
        # queue_size = 2 should be ok for one GPU.
        queue = collections.deque()

        def enqueue(n):
            for _ in range(n):
                data = self.sample(**sample_args)
                queue.append(jax.device_put(data, device=device))

        enqueue(queue_size)
        while queue:
            yield queue.popleft()
            enqueue(1)

    def download(self, from_idx: int, to_idx: int):
        """下载指定范围的 transition，用于将缓冲区数据传递给学习器。"""
        indices = np.arange(from_idx, to_idx)
        data_dict = self.sample(batch_size=len(indices), indx=indices)
        return to_idx, data_dict

    def get_download_iterator(self):
        """返回一个迭代器，每次迭代返回自上次位置到缓冲区末尾的所有新数据。"""
        last_idx = 0
        while True:
            if last_idx >= self._size:
                raise RuntimeError(f"last_idx {last_idx} >= self._size {self._size}")
            last_idx, batch = self.download(last_idx, self._size)
            yield batch
