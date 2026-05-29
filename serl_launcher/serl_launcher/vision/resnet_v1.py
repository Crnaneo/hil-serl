# =============================================================================
# 【视觉骨干网络模块】resnet_v1.py
# 文件功能：
#   实现 HIL-SERL 项目的核心视觉骨干网络——ResNet V1 系列编码器。
#   这些编码器将原始 RGB 图像（来自 RealSense 相机）编码为紧凑的特征向量，
#   供 SAC 策略网络（Actor/Critic）和奖励分类器使用。
#
# 主要组件：
#   - AddSpatialCoordinates: 为特征图追加空间坐标（位置感知）
#   - SpatialSoftmax: 空间 Softmax 池化，提取关键点期望坐标
#   - SpatialLearnedEmbeddings: 可学习的空间嵌入池化
#   - MyGroupNorm: 修正版 GroupNorm，支持3D/4D输入
#   - ResNetBlock: 标准残差块（ResNet-10/18/34）
#   - BottleneckResNetBlock: 瓶颈残差块（ResNet-50）
#   - ResNetEncoder: 完整 ResNet V1 编码器（核心骨干网络）
#   - PreTrainedResNetEncoder: 使用 ImageNet 预训练权重的编码器
#   - resnetv1_configs: 各类 ResNet 配置的预设字典
# =============================================================================
import functools as ft
from functools import partial
from typing import Any, Callable, Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from serl_launcher.vision.film_conditioning_layer import FilmConditioning
from serl_launcher.vision.data_augmentations import resize
ModuleDef = Any


class AddSpatialCoordinates(nn.Module):
    """
    【视觉骨干网络 - 空间坐标追加层】
    功能：在特征图的通道维度追加归一化的 (x, y) 坐标网格。
    作用：赋予网络空间位置感知能力，让卷积特征知道"我在图像的哪个位置"。
    输入: 形状为 [..., H, W, C] 的特征图
    输出: 形状为 [..., H, W, C+2] 的特征图（追加了 x, y 坐标通道）
    """
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        # 生成归一化到 [-1, 1] 范围的坐标网格（H x W x 2）
        grid = jnp.array(
            np.stack(
                np.meshgrid(*[np.arange(s) / (s - 1) * 2 - 1 for s in x.shape[-3:-1]]),
                axis=-1,
            ),
            dtype=self.dtype,
        ).transpose(1, 0, 2)

        # 若有 batch 维度，则广播 grid 至 batch size
        if x.ndim == 4:
            grid = jnp.broadcast_to(grid, [x.shape[0], *grid.shape])

        # 在通道维度拼接坐标，[..., H, W, C] -> [..., H, W, C+2]
        return jnp.concatenate([x, grid], axis=-1)


class SpatialSoftmax(nn.Module):
    """
    【视觉骨干网络 - 空间 Softmax 池化层】
    功能：对每个特征通道做 Softmax，计算激活的期望 (x, y) 坐标。
    作用：将 H x W x C 的特征图压缩为 2C 维的关键点坐标向量，
          特别适合机器人操作任务中的空间定位（如抓取位置）。
    输入: 形状为 [B, H, W, C] 的特征图
    输出: 形状为 [B, 2*C] 的期望坐标向量（每个通道的期望 x 和 y）
    参数:
        temperature: Softmax 温度（-1 表示可学习）
    """
    height: int
    width: int
    channel: int
    pos_x: jnp.ndarray
    pos_y: jnp.ndarray
    temperature: None
    log_heatmap: bool = False

    @nn.compact
    def __call__(self, features):
        # temperature=-1 时使用可学习温度参数，否则固定为 1.0
        if self.temperature == -1:
            from jax.nn import initializers

            temperature = self.param(
                "softmax_temperature", initializers.ones, (1), jnp.float32
            )
        else:
            temperature = 1.0

        # add batch dim if missing
        no_batch_dim = len(features.shape) < 4
        if no_batch_dim:
            features = features[None]

        assert len(features.shape) == 4
        batch_size, num_featuremaps = features.shape[0], features.shape[3]
        # reshape: [B, H, W, C] -> [B, C, H*W]
        features = features.transpose(0, 3, 1, 2).reshape(
            batch_size, num_featuremaps, self.height * self.width
        )

        # 对每个特征通道在空间维度做 Softmax，得到"注意力热图"
        softmax_attention = nn.softmax(features / temperature)
        # 计算每个通道的期望 x 和 y 坐标（即激活最强位置的加权平均）
        expected_x = jnp.sum(
            self.pos_x * softmax_attention, axis=2, keepdims=True
        ).reshape(batch_size, num_featuremaps)
        expected_y = jnp.sum(
            self.pos_y * softmax_attention, axis=2, keepdims=True
        ).reshape(batch_size, num_featuremaps)
        # 拼接 x, y 坐标 -> [B, 2*C]
        expected_xy = jnp.concatenate([expected_x, expected_y], axis=1)

        expected_xy = jnp.reshape(expected_xy, [batch_size, 2 * num_featuremaps])

        if no_batch_dim:
            expected_xy = expected_xy[0]
        return expected_xy


class SpatialLearnedEmbeddings(nn.Module):
    """
    【视觉骨干网络 - 可学习空间嵌入层】
    功能：使用可学习的空间核（H x W x C x num_features）对特征图做加权求和，
          将 [B, H, W, C] 的特征图压缩为 [B, C * num_features] 的嵌入向量。
    作用：比全局平均池化保留更多空间信息，同时比 Flatten 参数量小，
          是奖励分类器（reward_classifier）的默认池化方式。
    输入: 形状为 [B, H, W, C] 的特征图
    输出: 形状为 [B, C * num_features] 的特征向量
    """
    height: int
    width: int
    channel: int
    num_features: int = 5        # 每个通道提取的特征数量
    kernel_init: Callable = nn.initializers.lecun_normal()
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, features):
        """
        features is B x H x W X C
        """
        # 可学习的空间权重核，形状 [H, W, C, num_features]
        kernel = self.param(
            "kernel",
            self.kernel_init,
            (self.height, self.width, self.channel, self.num_features),
            self.param_dtype,
        )

        # add batch dim if missing
        no_batch_dim = len(features.shape) < 4
        if no_batch_dim:
            features = features[None]

        batch_size = features.shape[0]
        assert len(features.shape) == 4
        # 对 H, W 维度加权求和，得到 [B, C, num_features] 然后展平
        features = jnp.sum(
            jnp.expand_dims(features, -1) * jnp.expand_dims(kernel, 0), axis=(1, 2)
        )
        features = jnp.reshape(features, [batch_size, -1])

        if no_batch_dim:
            features = features[0]

        return features


class MyGroupNorm(nn.GroupNorm):
    """
    【视觉骨干网络 - 修正版 GroupNorm】
    功能：修复 Flax GroupNorm 不支持 3D 输入（无 batch 维）的 bug。
    作用：统一处理单样本（3D: H x W x C）和批量（4D: B x H x W x C）的归一化，
          供 ResNet 块中所有归一化层使用。
    """
    def __call__(self, x):
        if x.ndim == 3:
            # 单样本时临时添加 batch 维
            x = x[jnp.newaxis]
            x = super().__call__(x)
            return x[0]
        else:
            return super().__call__(x)


class ResNetBlock(nn.Module):
    """
    【视觉骨干网络 - 标准残差块】
    功能：实现标准的 2 层残差块（ResNet-10/18/34 使用）。
    结构：Conv(3x3) -> Norm -> Act -> Conv(3x3) -> Norm -> 残差连接 -> Act
    当输入输出形状不匹配时（如步长>1），使用 1x1 卷积对残差进行投影。
    """

    filters: int
    conv: ModuleDef
    norm: ModuleDef
    act: Callable
    strides: Tuple[int, int] = (1, 1)

    @nn.compact
    def __call__(
        self,
        x,
    ):
        residual = x
        # 主路径：3x3卷积 -> 归一化 -> 激活 -> 3x3卷积 -> 归一化
        y = self.conv(self.filters, (3, 3), self.strides)(x)
        y = self.norm()(y)
        y = self.act(y)
        y = self.conv(self.filters, (3, 3))(y)
        y = self.norm()(y)

        # 残差路径：当维度不匹配时用 1x1 卷积投影
        if residual.shape != y.shape:
            residual = self.conv(self.filters, (1, 1), self.strides, name="conv_proj")(
                residual
            )
            residual = self.norm(name="norm_proj")(residual)

        # 残差连接后激活
        return self.act(residual + y)


class BottleneckResNetBlock(nn.Module):
    """
    【视觉骨干网络 - 瓶颈残差块】
    功能：实现 3 层瓶颈结构的残差块（ResNet-50 使用）。
    结构：Conv(1x1) -> Norm -> Act -> Conv(3x3) -> Norm -> Act -> Conv(1x1 x4) -> Norm -> 残差 -> Act
    通过先降维（1x1）再升维（1x1 x4），减少 3x3 卷积的计算量。
    最后一层 Norm 的 scale 初始化为零，有助于训练稳定性。
    """

    filters: int
    conv: ModuleDef
    norm: ModuleDef
    act: Callable
    strides: Tuple[int, int] = (1, 1)

    @nn.compact
    def __call__(self, x):
        residual = x
        # 1x1 降维
        y = self.conv(self.filters, (1, 1))(x)
        y = self.norm()(y)
        y = self.act(y)
        # 3x3 特征提取
        y = self.conv(self.filters, (3, 3), self.strides)(y)
        y = self.norm()(y)
        y = self.act(y)
        # 1x1 升维（扩大 4 倍），末层 scale=0 初始化
        y = self.conv(self.filters * 4, (1, 1))(y)
        y = self.norm(scale_init=nn.initializers.zeros)(y)

        # 残差投影（当维度不匹配时）
        if residual.shape != y.shape:
            residual = self.conv(
                self.filters * 4, (1, 1), self.strides, name="conv_proj"
            )(residual)
            residual = self.norm(name="norm_proj")(residual)

        return self.act(residual + y)


class ResNetEncoder(nn.Module):
    """
    【★ 视觉骨干网络核心 ★】ResNet V1 图像编码器
    功能：将原始 RGB 图像（128x128x3）编码为紧凑的固定维度特征向量。
    用途：
      - 作为 SAC Actor/Critic 网络的视觉骨干，处理来自 RealSense 相机的观测
      - 作为奖励分类器（BinaryClassifier）的视觉特征提取器
    处理流程：
      1. 图像归一化（ImageNet 均值和方差）
      2. 可选：追加空间坐标（AddSpatialCoordinates）
      3. 7x7 初始卷积 + 最大池化（2x下采样）
      4. 多个 Stage 的残差块（每 Stage 首块步长2下采样）
      5. 可选：FiLM 条件化或乘法条件化
      6. 全局池化（avg/max/spatial_softmax/spatial_learned_embeddings）
      7. 可选：Bottleneck 线性投影压缩维度
    参数说明:
      stage_sizes: 每个 Stage 包含的残差块数量，如 (1,1,1,1) 为 ResNet-10
      block_cls: 残差块类型（ResNetBlock 或 BottleneckResNetBlock）
      pre_pooling: True 时返回池化前的特征图（梯度截断），用于冻结编码器
      use_film: 是否使用 FiLM 条件化（用于多模态条件输入）
    """

    stage_sizes: Sequence[int]
    block_cls: ModuleDef
    num_filters: int = 64
    dtype: Any = jnp.float32
    act: str = "relu"
    conv: ModuleDef = nn.Conv
    norm: str = "group"           # 归一化类型：group/layer（不支持 batch）
    add_spatial_coordinates: bool = False
    pooling_method: str = "avg"   # 池化方式：avg/max/spatial_softmax/spatial_learned_embeddings/none
    use_spatial_softmax: bool = False
    softmax_temperature: float = 1.0
    use_multiplicative_cond: bool = False
    num_spatial_blocks: int = 8   # spatial_learned_embeddings 的特征数
    use_film: bool = False        # 是否启用 FiLM 特征条件化
    bottleneck_dim: Optional[int] = None  # 瓶颈投影维度（None 表示不投影）
    pre_pooling: bool = True      # True=返回池化前特征图（冻结模式）
    image_size: tuple = (128, 128)

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        train: bool = True,
        cond_var=None,         # FiLM/乘法条件化的条件变量
        stop_gradient=False,
    ):
        # 图像尺寸适配：若输入不是目标尺寸则双线性插值缩放
        if observations.shape[-3:-1] != self.image_size:
            observations = resize(observations, self.image_size)

        # 使用 ImageNet 均值和方差做归一化，像素值 [0,255] -> 标准化浮点
        mean = jnp.array([0.485, 0.456, 0.406])
        std = jnp.array([0.229, 0.224, 0.225])
        x = (observations.astype(jnp.float32) / 255.0 - mean) / std

        # 可选：拼接 (x, y) 空间坐标到输入通道
        if self.add_spatial_coordinates:
            x = AddSpatialCoordinates(dtype=self.dtype)(x)

        # 构建卷积层（Kaiming 初始化，无 bias）
        conv = partial(
            self.conv,
            use_bias=False,
            dtype=self.dtype,
            kernel_init=nn.initializers.kaiming_normal(),
        )
        if self.norm == "batch":
            raise NotImplementedError
        elif self.norm == "group":
            # 默认使用 GroupNorm，适合小 batch 的 RL 训练
            norm = partial(MyGroupNorm, num_groups=4, epsilon=1e-5, dtype=self.dtype)
        elif self.norm == "layer":
            norm = partial(
                nn.LayerNorm,
                epsilon=1e-5,
                dtype=self.dtype,
            )
        else:
            raise ValueError("norm not found")

        act = getattr(nn, self.act)

        # ---- 初始卷积层（步长2，7x7）+ 最大池化（步长2）----
        # 输入: [B, 128, 128, 3]  输出: [B, 32, 32, num_filters]
        x = conv(
            self.num_filters,
            (7, 7),
            (2, 2),
            padding=[(3, 3), (3, 3)],
            name="conv_init",
        )(x)

        x = norm(name="norm_init")(x)
        x = act(x)
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding="SAME")

        # ---- 堆叠多个残差 Stage ----
        # 每个 Stage 第一个块步长2下采样（首 Stage 除外）
        for i, block_size in enumerate(self.stage_sizes):
            for j in range(block_size):
                stride = (2, 2) if i > 0 and j == 0 else (1, 1)
                x = self.block_cls(
                    self.num_filters * 2**i,
                    strides=stride,
                    conv=conv,
                    norm=norm,
                    act=act,
                )(x)
                # 可选：FiLM 条件化（用条件变量调制特征图的 scale 和 shift）
                if self.use_film:
                    assert (
                        cond_var is not None
                    ), "Cond var is None, nothing to condition on"
                    x = FilmConditioning()(x, cond_var)
                # 可选：乘法条件化（用条件变量对特征做逐元素乘法）
                if self.use_multiplicative_cond:
                    assert (
                        cond_var is not None
                    ), "Cond var is None, nothing to condition on"
                    cond_out = nn.Dense(
                        x.shape[-1], kernel_init=nn.initializers.xavier_normal()
                    )(cond_var)
                    x_mult = jnp.expand_dims(jnp.expand_dims(cond_out, 1), 1)
                    x = x * x_mult

        # ---- 冻结编码器模式：在池化前截断梯度并返回特征图 ----
        # 用于奖励分类器：编码器使用 ImageNet 预训练权重，不参与 RL 训练
        if self.pre_pooling:
            return jax.lax.stop_gradient(x)
            # return x

        # ---- 全局池化：将特征图 [B, H, W, C] 压缩为向量 ----
        if self.pooling_method == "spatial_learned_embeddings":
            # 可学习空间嵌入池化（奖励分类器常用）
            height, width, channel = x.shape[-3:]
            x = SpatialLearnedEmbeddings(
                height=height,
                width=width,
                channel=channel,
                num_features=self.num_spatial_blocks,
            )(x)
            x = nn.Dropout(0.1, deterministic=not train)(x)
        elif self.pooling_method == "spatial_softmax":
            # 空间 Softmax 池化（提取关键点坐标）
            height, width, channel = x.shape[-3:]
            pos_x, pos_y = jnp.meshgrid(
                jnp.linspace(-1.0, 1.0, height), jnp.linspace(-1.0, 1.0, width)
            )
            pos_x = pos_x.reshape(height * width)
            pos_y = pos_y.reshape(height * width)
            x = SpatialSoftmax(
                height, width, channel, pos_x, pos_y, self.softmax_temperature
            )(x)
        elif self.pooling_method == "avg":
            # 全局平均池化（SAC 策略网络常用）
            x = jnp.mean(x, axis=(-3, -2))
        elif self.pooling_method == "max":
            # 全局最大池化
            x = jnp.max(x, axis=(-3, -2))
        elif self.pooling_method == "none":
            pass
        else:
            raise ValueError("pooling method not found")

        # 可选：Bottleneck 线性投影 + LayerNorm + tanh（压缩特征维度）
        if self.bottleneck_dim is not None:
            x = nn.Dense(self.bottleneck_dim)(x)
            x = nn.LayerNorm()(x)
            x = nn.tanh(x)

        return x


class PreTrainedResNetEncoder(nn.Module):
    """
    【视觉骨干网络 - 预训练 ResNet 编码器包装器】
    功能：在 ImageNet 预训练的 ResNet 编码器（pre_pooling=True，梯度冻结）之上，
          添加可训练的池化层和可选的 Bottleneck 投影。
    用途：奖励分类器使用此类，冻结 ResNet 主体，只训练池化和投影层。
    流程：
      1. 调用冻结的 pretrained_encoder 提取特征图（梯度截断）
      2. 应用指定的池化方法（通常为 spatial_learned_embeddings）
      3. 可选：Bottleneck 投影压缩到 256 维
    """
    pooling_method: str = "avg"
    use_spatial_softmax: bool = False
    softmax_temperature: float = 1.0
    num_spatial_blocks: int = 8
    bottleneck_dim: Optional[int] = None
    pretrained_encoder: nn.module = None  # 已冻结梯度的预训练 ResNet 编码器

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        encode: bool = True,  # False 时跳过编码（输入已是特征图）
        train: bool = True,
    ):
        x = observations
        # 调用预训练编码器提取特征图（内部已 stop_gradient）
        if encode:
            x = self.pretrained_encoder(x, train=train)

        if self.pooling_method == "spatial_learned_embeddings":
            height, width, channel = x.shape[-3:]
            x = SpatialLearnedEmbeddings(
                height=height,
                width=width,
                channel=channel,
                num_features=self.num_spatial_blocks,
            )(x)
            x = nn.Dropout(0.1, deterministic=not train)(x)
        elif self.pooling_method == "spatial_softmax":
            height, width, channel = x.shape[-3:]
            pos_x, pos_y = jnp.meshgrid(
                jnp.linspace(-1.0, 1.0, height), jnp.linspace(-1.0, 1.0, width)
            )
            pos_x = pos_x.reshape(height * width)
            pos_y = pos_y.reshape(height * width)
            x = SpatialSoftmax(
                height, width, channel, pos_x, pos_y, self.softmax_temperature
            )(x)
        elif self.pooling_method == "avg":
            x = jnp.mean(x, axis=(-3, -2))
        elif self.pooling_method == "max":
            x = jnp.max(x, axis=(-3, -2))
        elif self.pooling_method == "none":
            pass
        else:
            raise ValueError("pooling method not found")

        if self.bottleneck_dim is not None:
            x = nn.Dense(self.bottleneck_dim)(x)
            x = nn.LayerNorm()(x)
            x = nn.tanh(x)

        return x


# =============================================================================
# 【视觉骨干网络 - 预设配置字典】
# 提供各类 ResNet 变体的预配置，通过字符串名称直接使用。
# 命名规则：
#   resnetv1-{层数}         : 标准版，包含完整池化，参数可训练
#   resnetv1-{层数}-frozen  : 冻结版（pre_pooling=True），梯度截断，供奖励分类器使用
#   resnetv1-{层数}-bridge  : Bridge 版，使用 spatial_learned_embeddings 池化
#   resnetv1-{层数}-*-film  : 带 FiLM 条件化的版本
#
# HIL-SERL 中实际使用：
#   - "resnetv1-10-frozen": 奖励分类器（reward_classifier.py）
#   - "resnetv1-10": 默认 SAC 视觉策略（serl_launcher/utils/launcher.py）
# =============================================================================
resnetv1_configs = {
    "resnetv1-10": ft.partial(
        ResNetEncoder, stage_sizes=(1, 1, 1, 1), block_cls=ResNetBlock
    ),
    "resnetv1-10-frozen": ft.partial(
        # ★ 奖励分类器使用：冻结 ResNet-10 主体，梯度不回传到此编码器
        ResNetEncoder, stage_sizes=(1, 1, 1, 1), block_cls=ResNetBlock, pre_pooling=True
    ),
    "resnetv1-18": ft.partial(
        ResNetEncoder, stage_sizes=(2, 2, 2, 2), block_cls=ResNetBlock
    ),
    "resnetv1-18-frozen": ft.partial(
        ResNetEncoder, stage_sizes=(2, 2, 2, 2), block_cls=ResNetBlock, pre_pooling=True
    ),
    "resnetv1-34": ft.partial(
        ResNetEncoder, stage_sizes=(3, 4, 6, 3), block_cls=ResNetBlock
    ),
    "resnetv1-50": ft.partial(
        ResNetEncoder, stage_sizes=[3, 4, 6, 3], block_cls=BottleneckResNetBlock
    ),
    "resnetv1-18-deeper": ft.partial(
        ResNetEncoder, stage_sizes=(3, 3, 3, 3), block_cls=ResNetBlock
    ),
    "resnetv1-18-deepest": ft.partial(
        ResNetEncoder, stage_sizes=(4, 4, 4, 4), block_cls=ResNetBlock
    ),
    "resnetv1-18-bridge": ft.partial(
        ResNetEncoder,
        stage_sizes=(2, 2, 2, 2),
        block_cls=ResNetBlock,
        num_spatial_blocks=8,
    ),
    "resnetv1-34-bridge": ft.partial(
        ResNetEncoder,
        stage_sizes=(3, 4, 6, 3),
        block_cls=ResNetBlock,
        num_spatial_blocks=8,
    ),
    "resnetv1-34-bridge-film": ft.partial(
        ResNetEncoder,
        stage_sizes=(3, 4, 6, 3),
        block_cls=ResNetBlock,
        num_spatial_blocks=8,
        use_film=True,
    ),
    "resnetv1-50-bridge": ft.partial(
        ResNetEncoder,
        stage_sizes=(3, 4, 6, 3),
        block_cls=BottleneckResNetBlock,
        num_spatial_blocks=8,
    ),
    "resnetv1-50-bridge-film": ft.partial(
        ResNetEncoder,
        stage_sizes=(3, 4, 6, 3),
        block_cls=BottleneckResNetBlock,
        num_spatial_blocks=8,
        use_film=True,
    ),
}
