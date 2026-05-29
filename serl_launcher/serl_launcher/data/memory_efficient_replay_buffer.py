# =============================================================================
# 【内存高效缓冲区模块】memory_efficient_replay_buffer.py
# 文件功能：
#   实现内存高效的图像观测 Replay Buffer。
#   普通缓冲区中，每个 transition 存储 obs 和 next_obs 两张图像，
#   而此缓冲区利用观测的时序性，只存储每个时刻的1张图像，
#   采样时再用滑动窗口展开得到 obs + next_obs（内存占用减半）。
#
# 重要特性：
#   - 专门处理 pixel_keys（图像键）指定的图像观测
#   - 支持帧堆叠（frame stacking），每次返回连续 T 帧的图像
#   - next_obs 的图像局部是 obs 的加 1 帧（没有额外存储）
# =============================================================================
import copy
from typing import Iterable, Optional, Tuple

import gymnasium as gym
import numpy as np
from serl_launcher.data.dataset import DatasetDict, _sample
from serl_launcher.data.replay_buffer import ReplayBuffer
from flax.core import frozen_dict
from gymnasium.spaces import Box


class MemoryEfficientReplayBuffer(ReplayBuffer):
    """
    【★ 缓冲区 - 内存高效图像 Replay Buffer】
    功能：专为包含图像观测的 RL 任务设计的高效缓冲区。
    节内存原理：
      - 存储时：每个 transition 只存储一张图像（obs = obs[t] 的21 帧）
      - 采样时：用滑动窗口 (stride_tricks) 自动展开得到堆叠帧
      - next_obs 图像 = obs 的后一帧（相邻内存读取）
    适用场景：RealSense 相机 + 清醒帧堆叠，防止图像数据占用过多内存。
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        pixel_keys: Tuple[str, ...] = ("pixels",),  # 需要内存高效存储的图像键
        include_next_actions: Optional[bool] = False,
        include_grasp_penalty: Optional[bool] = False,
    ):
        self.pixel_keys = pixel_keys

        observation_space = copy.deepcopy(observation_space)
        self._num_stack = None
        # 解析帧堆叠数量和单帧维度
        for pixel_key in self.pixel_keys:
            pixel_obs_space = observation_space.spaces[pixel_key]
            if self._num_stack is None:
                self._num_stack = pixel_obs_space.shape[0]  # 帧堆叠数，如 T=1
            else:
                assert self._num_stack == pixel_obs_space.shape[0]
            self._unstacked_dim_size = pixel_obs_space.shape[-1]  # 单帧通道数，如 C=3
            low = pixel_obs_space.low[0]
            high = pixel_obs_space.high[0]
            # 将内存存储的图像空间改为单帧（[H, W, C]）
            unstacked_pixel_obs_space = Box(
                low=low, high=high, dtype=pixel_obs_space.dtype
            )
            observation_space.spaces[pixel_key] = unstacked_pixel_obs_space

        # next_obs 的图像键不存储（通过滑动窗口推断）
        next_observation_space_dict = copy.deepcopy(observation_space.spaces)
        for pixel_key in self.pixel_keys:
            next_observation_space_dict.pop(pixel_key)
        next_observation_space = gym.spaces.Dict(next_observation_space_dict)

        self._first = True                                                # 是否是 episode 的第一帧
        self._is_correct_index = np.full(capacity, False, dtype=bool)    # 标记哪些索引可用于采样

        super().__init__(
            observation_space,
            action_space,
            capacity,
            next_observation_space=next_observation_space,
            include_next_actions=include_next_actions,
            include_grasp_penalty=include_grasp_penalty,
        )

    def insert(self, data_dict: DatasetDict):
        """
        向缓冲区插入一个 transition，内存高效地处理图像帧堆叠。
        特殊处理：
          - episode 开始时：将 obs 中所有堆叠帧都写入（初始化历史帧）
          - episode 进行中：只写入 next_obs 的最后一帧
          - 对所写入位置的前后 num_stack 个位置标记为不可采样（二进制长度过段）
        """
        if self._insert_index == 0 and self._capacity == len(self) and not self._first:
            # 缓冲区完全填满且回到头部时，保持最后 num_stack 帧的连续性
            indxs = np.arange(len(self) - self._num_stack, len(self))
            for indx in indxs:
                element = super().sample(1, indx=indx)
                self._is_correct_index[self._insert_index] = False
                super().insert(element)

        data_dict = data_dict.copy()
        data_dict["observations"] = data_dict["observations"].copy()
        data_dict["next_observations"] = data_dict["next_observations"].copy()

        # 取出图像数据，只属于非图像的部分继续存储
        obs_pixels = {}
        next_obs_pixels = {}
        for pixel_key in self.pixel_keys:
            obs_pixels[pixel_key] = data_dict["observations"].pop(pixel_key)
            next_obs_pixels[pixel_key] = data_dict["next_observations"].pop(pixel_key)

        if self._first:
            # episode 第一帧：将 obs 中所有堆叠帧分别写入缓冲区以初始化帧历史
            for i in range(self._num_stack):
                for pixel_key in self.pixel_keys:
                    data_dict["observations"][pixel_key] = obs_pixels[pixel_key][i]

                self._is_correct_index[self._insert_index] = False  # 这些帧不可采样
                super().insert(data_dict)

        # 只存储 next_obs 的最后一帧（实际的新观测）
        for pixel_key in self.pixel_keys:
            data_dict["observations"][pixel_key] = next_obs_pixels[pixel_key][-1]

        self._first = data_dict["dones"]  # episode 结束后下一步为新 episode

        self._is_correct_index[self._insert_index] = True  # 此位置可采样
        super().insert(data_dict)

        # 将当前位置的后 num_stack 个位置标记为不可采样（等待它们被写入）
        for i in range(self._num_stack):
            indx = (self._insert_index + i) % len(self)
            self._is_correct_index[indx] = False

    def sample(
        self,
        batch_size: int,
        keys: Optional[Iterable[str]] = None,
        indx: Optional[np.ndarray] = None,
        pack_obs_and_next_obs: bool = False,
    ) -> frozen_dict.FrozenDict:
        """Samples from the replay buffer.

        Args:
            batch_size: Minibatch size.
            keys: Keys to sample.
            indx: Take indices instead of sampling.
            pack_obs_and_next_obs: whether to pack img and next_img into one image.
                It's useful when they have overlapping frames.
                — 将 obs 和 next_obs 的图像打包为 [B, T+1, H, W, C]，
                  学习器端再通过 _unpack 分离，减少传输量。

        Returns:
            A frozen dictionary.
        """
        # 随机采样索引，确保采到标记为可用的位置
        if indx is None:
            if hasattr(self.np_random, "integers"):
                indx = self.np_random.integers(len(self), size=batch_size)
            else:
                indx = self.np_random.randint(len(self), size=batch_size)

            for i in range(batch_size):
                # 若采到不可用索引，重新采样
                while not self._is_correct_index[indx[i]]:
                    if hasattr(self.np_random, "integers"):
                        indx[i] = self.np_random.integers(len(self))
                    else:
                        indx[i] = self.np_random.randint(len(self))
        else:
            raise NotImplementedError()

        if keys is None:
            keys = self.dataset_dict.keys()
        else:
            assert "observations" in keys

        keys = list(keys)
        keys.remove("observations")  # 图像观测单独处理
        batch = super().sample(batch_size, keys, indx)
        batch = batch.unfreeze()

        obs_keys = self.dataset_dict["observations"].keys()
        obs_keys = list(obs_keys)
        for pixel_key in self.pixel_keys:
            obs_keys.remove(pixel_key)

        # 采样非图像的观测字段（state 等）
        batch["observations"] = {}
        for k in obs_keys:
            batch["observations"][k] = _sample(
                self.dataset_dict["observations"][k], indx
            )

        for pixel_key in self.pixel_keys:
            obs_pixels = self.dataset_dict["observations"][pixel_key]
            # 用滑动窗口展开帧堆叠 -> [N, H, W, C, T+1]
            obs_pixels = np.lib.stride_tricks.sliding_window_view(
                obs_pixels, self._num_stack + 1, axis=0
            )
            obs_pixels = obs_pixels[indx - self._num_stack]
            # 转置: [B, H, W, C, T] -> [B, T, H, W, C]（符合 jaxrl_m 约定）
            obs_pixels = obs_pixels.transpose((0, 4, 1, 2, 3))

            if pack_obs_and_next_obs:
                # 打包模式：返回 [B, T+1, H, W, C]，学习器端再分离
                batch["observations"][pixel_key] = obs_pixels
            else:
                # 分离模式： obs=[B, T, H, W, C], next_obs=[B, T, H, W, C]
                batch["observations"][pixel_key] = obs_pixels[:, :-1, ...]
                if "next_observations" in keys:
                    batch["next_observations"][pixel_key] = obs_pixels[:, 1:, ...]

        return frozen_dict.freeze(batch)
