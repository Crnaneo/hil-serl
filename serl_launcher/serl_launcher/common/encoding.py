# =============================================================================
# 【观测编码封装模块】encoding.py
# 文件功能：
#   实现多模态观测的编码封装层。
#   将多相机图像观测（隔进包括帧堆叠）和可选的本体感知
#   （tcp 位姿、速度、力矩 等）编码并拼接为一个平坦向量。
#   被 SAC Actor/Critic 和奖励分类器山上使用。
# =============================================================================
from typing import Dict, Iterable, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
from einops import rearrange, repeat


class EncodingWrapper(nn.Module):
    """
    【视觉编码封装层】
    功能：将字典形式的多相机观测编码为一个平坦特征向量。
    处理流程：
      1. 对每个 image_key 的图像应用对应的视觉骨干编码器（ResNet）
      2. 将帧堆叠维度展平并拼接到通道维
      3. 拼接多相机编码展平向量
      4. 可选：将本体感知 state (tcp_pose, vel 等) 投影后拼接
    Args:
        encoder: 封装名 -> 视觉编码器的字典
        use_proprio: 是否拼接本体感知
        proprio_latent_dim: 本体感知投影维度（默认 64）
        enable_stacking: 是否展平帧堆叠维度
        image_keys: 图像键名列表
    """

    encoder: nn.Module
    use_proprio: bool
    proprio_latent_dim: int = 64
    enable_stacking: bool = False
    image_keys: Iterable[str] = ("image",)

    @nn.compact
    def __call__(
        self,
        observations: Dict[str, jnp.ndarray],
        train=False,
        stop_gradient=False,
        is_encoded=False,
    ) -> jnp.ndarray:
        # encode images with encoder
        # 对每个图像键应用对应的视觉编码器
        encoded = []
        for image_key in self.image_keys:
            image = observations[image_key]
            if not is_encoded:
                if self.enable_stacking:
                    # Combine stacking and channels into a single dimension
                    # 将帧堆叠维度展平入通道维度，供卷积网络处理
                    if len(image.shape) == 4:
                        image = rearrange(image, "T H W C -> H W (T C)")
                    if len(image.shape) == 5:
                        image = rearrange(image, "B T H W C -> B H W (T C)")

            # 调用视觉骨干进行编码
            image = self.encoder[image_key](image, train=train, encode=not is_encoded)

            # 可选：截断梯度（冻结编码器时使用）
            if stop_gradient:
                image = jax.lax.stop_gradient(image)

            encoded.append(image)

        # 将多相机特征向量在最后一维拼接
        encoded = jnp.concatenate(encoded, axis=-1)

        if self.use_proprio:
            # 将状态展平并投影到 proprio_latent_dim 维
            # project state to embeddings as well
            state = observations["state"]
            if self.enable_stacking:
                # Combine stacking and channels into a single dimension
                if len(state.shape) == 2:
                    state = rearrange(state, "T C -> (T C)")
                    encoded = encoded.reshape(-1)
                if len(state.shape) == 3:
                    state = rearrange(state, "B T C -> B (T C)")
            # 本体感知投影 + LayerNorm + tanh 激活
            state = nn.Dense(
                self.proprio_latent_dim, kernel_init=nn.initializers.xavier_uniform()
            )(state)
            state = nn.LayerNorm()(state)
            state = nn.tanh(state)
            # 拼接视觉特征和本体感知
            encoded = jnp.concatenate([encoded, state], axis=-1)

        return encoded
