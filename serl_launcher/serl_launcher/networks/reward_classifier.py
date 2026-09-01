# =============================================================================
# 【奖励分类器模块】reward_classifier.py
# 文件功能：
#   实现基于视觉的奖励信号分类器。
#   HIL-SERL 中使用分类器替代人工定义的奖励函数：
#     - 训练区分“任务成功”与“任务失败”的二分类器（BinaryClassifier）
#     - 训练多类别分类的 N 分类器（NWayClassifier）
#   分类器使用冻结的 ResNet-10（ImageNet 预训练）作为视觉骨干，
#   只训练池化层和分类头。
#
# 训练方式：见 examples/train_reward_classifier.py
# 使用方式：在 franka_env 中加载分类器，对每步的观测做预测，
#             预测 logit > 0 时判定为成功，输出 reward=1
# =============================================================================
import pickle as pkl
import jax
from jax import numpy as jnp
import flax.linen as nn
from flax.training.train_state import TrainState
from flax.training import checkpoints
import optax
from typing import Callable, Dict, List
import requests
import os
from tqdm import tqdm

from serl_launcher.vision.resnet_v1 import resnetv1_configs, PreTrainedResNetEncoder
from serl_launcher.common.encoding import EncodingWrapper


class BinaryClassifier(nn.Module):
    """
    【★ 奖励分类器 - 二分类网络】
    功能：基于视觉特征输出单个 logit，判断当前状态是否为任务成功状态。
    网络结构：视觉编码器 -> Dense(256) -> Dropout(0.1) -> LayerNorm -> ReLU -> Dense(1)
    输入：多相机观测字典（局部相机 + 腕部相机）
    输出：单个 logit（>0 表示成功，<0 表示失败）
    """
    encoder_def: nn.Module   # 视觉编码器（EncodingWrapper 封装 ResNet）
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x, train=False):
        # 调用视觉骨干提取特征
        x = self.encoder_def(x, train=train)
        # 分类头：Dense -> Dropout -> LayerNorm -> ReLU -> Dense(1)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.Dropout(0.1)(x, deterministic=not train)
        x = nn.LayerNorm()(x)
        x = nn.relu(x)
        x = nn.Dense(1)(x)
        return x

class NWayClassifier(nn.Module):
    """
    【奖励分类器 - N 分类网络】
    功能：基于视觉特征输出 N 个 logit，用于多类别奖励判断。
    示例：n_way=3 可表示：失败/正常/成功三种状态。
    网络结构与 BinaryClassifier 相同，最后层输出维度改为 n_way。
    """
    encoder_def: nn.Module   # 视觉编码器
    hidden_dim: int = 256
    n_way: int = 3           # 分类类别数

    @nn.compact
    def __call__(self, x, train=False):
        x = self.encoder_def(x, train=train)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.Dropout(0.1)(x, deterministic=not train)
        x = nn.LayerNorm()(x)
        x = nn.relu(x)
        x = nn.Dense(self.n_way)(x)
        return x


def create_classifier(
    key: jnp.ndarray,
    sample: Dict,
    image_keys: List[str],
    n_way: int = 2,
    learning_rate: float = 1e-4,
):
    """
    【奖励分类器 - 创建函数】
    功能：创建和初始化奖励分类器，并自动下载/加载 ResNet-10 预训练权重。
    分类器架构：
      - 预训练编码器: ResNet-10 (frozen, ImageNet 预训练，加载后梯度截断)
      - 池化: SpatialLearnedEmbeddings (8 块，bottleneck=256)
      - 分类头: BinaryClassifier (n_way=2) 或 NWayClassifier (n_way>2)
    参数:
        key: JAX PRNG Key
        sample: 示例观测字典（用于推断参数形状）
        image_keys: 图像键列表，如 ["wrist_1", "wrist_2"]
        n_way: 分类类别数（2表示二分类）
    返回: Flax TrainState（包含模型参数和 Adam 优化器）
    """
    # 构建冻结的 ResNet-10 预训练编码器（返回池化前特征图）
    pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
        pre_pooling=True,
        name="pretrained_encoder",
    )
    # 为每个图像相机构建一个 PreTrainedResNetEncoder
    # （使用 spatial_learned_embeddings 池化，bottleneck 到 256 维）
    encoders = {
        image_key: PreTrainedResNetEncoder(
            pooling_method="spatial_learned_embeddings",
            num_spatial_blocks=8,
            bottleneck_dim=256,
            pretrained_encoder=pretrained_encoder,
            name=f"encoder_{image_key}",
        )
        for image_key in image_keys
    }
    # 将多相机编码器包装入 EncodingWrapper（不使用本体感知 proprio）
    encoder_def = EncodingWrapper(
        encoder=encoders,
        use_proprio=False,
        enable_stacking=False,
        image_keys=image_keys,
    )
    # 根据 n_way 选择分类器类型
    if n_way == 2:
        classifier_def = BinaryClassifier(encoder_def=encoder_def)
    else:
        classifier_def = NWayClassifier(encoder_def=encoder_def, n_way=n_way)
    params = classifier_def.init(key, sample)["params"]
    # 创建 Flax TrainState，使用 Adam 优化器
    classifier = TrainState.create(
        apply_fn=classifier_def.apply,
        params=params,
        tx=optax.adam(learning_rate=learning_rate),
    )

    # ---- 自动下载/加载 ResNet-10 ImageNet 预训练权重 ----
    file_name = "resnet10_params.pkl"
    # Construct the full path to the file
    file_path = os.path.expanduser("~/.serl/")
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    file_path = os.path.join(file_path, file_name)
    # Check if the file exists
    if os.path.exists(file_path):
        print(f"The ResNet-10 weights already exist at '{file_path}'.")
    else:
        # 从 GitHub releases 下载 ResNet-10 ImageNet 预训练权重
        url = f"https://github.com/rail-berkeley/serl/releases/download/resnet10/{file_name}"
        print(f"Downloading file from {url}")

        # Streaming download with progress bar
        try:
            response = requests.get(url, stream=True)
            total_size = int(response.headers.get("content-length", 0))
            block_size = 1024  # 1 Kibibyte
            t = tqdm(total=total_size, unit="iB", unit_scale=True)
            with open(file_path, "wb") as f:
                for data in response.iter_content(block_size):
                    t.update(len(data))
                    f.write(data)
            t.close()
            if total_size != 0 and t.n != total_size:
                raise Exception("Error, something went wrong with the download")
        except Exception as e:
            raise RuntimeError(e)
        print("Download complete!")

    # 加载预训练权重并填充到分类器编码器的对应层
    with open(file_path, "rb") as f:
        encoder_params = pkl.load(f)
            
    param_count = sum(x.size for x in jax.tree_leaves(encoder_params))
    print(
        f"Loaded {param_count/1e6}M parameters from ResNet-10 pretrained on ImageNet-1K"
    )
    new_params = classifier.params
    for image_key in image_keys:
        if "pretrained_encoder" in new_params["encoder_def"][f"encoder_{image_key}"]:
            for k in new_params["encoder_def"][f"encoder_{image_key}"][
                "pretrained_encoder"
            ]:
                if k in encoder_params:
                    # 承载预训练权重到编码器的对应层
                    new_params["encoder_def"][f"encoder_{image_key}"][
                        "pretrained_encoder"
                    ][k] = encoder_params[k]
                    print(f"replaced {k} in encoder_{image_key}")

    classifier = classifier.replace(params=new_params)
    return classifier

def load_classifier_func(
    key: jnp.ndarray,
    sample: Dict,
    image_keys: List[str],
    checkpoint_path: str,
    n_way: int = 2,
) -> Callable[[Dict], jnp.ndarray]:
    """
    【奖励分类器 - 加载并返回推断函数】
    功能：从检查点加载剖局4训练好的分类器，并返回 JIT 编译的推断函数。
    返回的函数接受观测字典，输出分类器的 logits。
    在 franka_env 中被包装为 compute_reward() 使用。
    参数:
        key: JAX PRNG Key
        sample: 示例观测
        image_keys: 图像键列表
        checkpoint_path: 检查点目录路径
        n_way: 分类类别数
    返回: 
        func: JIT 编译的推断函数，输入观测 -> 输出 logits
    """
    classifier = create_classifier(key, sample, image_keys, n_way=n_way)
    # 从检查点恢复分类器参数
    classifier = checkpoints.restore_checkpoint(
        checkpoint_path,
        target=classifier,
    )
    # 封装为静态推断函数（train=False 使 Dropout 失活）
    func = lambda obs: classifier.apply_fn(
        {"params": classifier.params}, obs, train=False
    )
    # JIT 编译，加速奖励推断计算
    func = jax.jit(func)
    return func
