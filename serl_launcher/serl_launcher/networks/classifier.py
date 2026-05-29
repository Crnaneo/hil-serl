# =============================================================================
# 【分类器网络模块】classifier.py
# 文件功能：
#   实现基于视觉特征的二分类网络，用于 HG-DAgger 训练或其他分类任务。
#   注意：奖励分类器使用的是 networks/reward_classifier.py 中的 BinaryClassifier，
#           此处的 BinaryClassifier 结构更加灵活，支持返回中间特征表示。
# =============================================================================
import flax.linen as nn
from einops import rearrange


class BinaryClassifier(nn.Module):
    """
    【分类器网络 - 灵活二分类器】
    功能：基于已编码的视觉特征进行二分类，支持多种模式。
    和 rewards_classifier.py 中的 BinaryClassifier 区别：
      - 支持 return_encoded：返回中间特征表示（而非分类 logit）
      - 支持 classify_encoded：输入已经是编码后的特征向量
    应用：HG-DAgger 训练中判断是否需要人类干预。
    """
    pretrained_encoder: nn.Module  # 冻结的预训练视觉骨干（ResNet）
    encoder: nn.Module             # 包含池化层的完整编码器（EncodingWrapper）
    network: nn.Module             # MLP 分类头
    enable_stacking: bool = False  # 是否展平帧堆叠维度

    @nn.compact
    def __call__(self, x, train=False, return_encoded=False, classify_encoded=False):
        """
        前向传播。
        参数：
            x: 观测字典或已编码特征
            train: 是否训练模式（影响 Dropout）
            return_encoded: True 时返回预训练编码器的特征图（不过分类头）
            classify_encoded: True 时输入已是编码后的特征（跳过编码器）
        """
        if return_encoded:
            # 返回中间特征模式：展平帧堆叠，返回预训练编码器输出（梯度截断）
            if self.enable_stacking:
                # Combine stacking and channels into a single dimension
                if len(x.shape) == 4:
                    x = rearrange(x, "T H W C -> H W (T C)")
                if len(x.shape) == 5:
                    x = rearrange(x, "B T H W C -> B H W (T C)")
            x = self.pretrained_encoder(x, train=train)
            return x

        # 完整分类模式：编码器 -> MLP 分类头 -> logit
        x = self.encoder(x, train=train, is_encoded=classify_encoded)
        x = self.network(x, train=train)
        x = nn.Dense(1)(x).squeeze()
        return x
