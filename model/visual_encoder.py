import torch
import torchvision.models as models
from torch import nn

from model.saliency_config import SaliencyConfig


class VisualEncoder(nn.Module):
    def __init__(self, config: SaliencyConfig):
        super(VisualEncoder, self).__init__()
        self.image_size = config.img_shape
        self.token_num = config.img_token_num
        self.model_name = config.visual_model_name
        self.embedding_dim = config.hidden_size
        try:
            # 获取模型构造函数
            model_fn = getattr(models, self.model_name)
            # 加载模型
            self.backbone = model_fn(weights='DEFAULT')
            out_features = self.backbone.fc.out_features
            self.fc = nn.Linear(out_features, self.token_num * self.embedding_dim)
        except AttributeError:
            raise ValueError(f"模型名称 '{self.model_name}' 无效。请确保该模型存在于 torchvision.models 中。")

    def forward(self, x) -> torch.Tensor:
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.reshape((-1, self.token_num, self.embedding_dim))
