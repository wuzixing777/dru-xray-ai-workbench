import torch
import torch.nn as nn
from torch import Tensor
from models.transformer.models import swin_transformer
from models.uald import UALD

class FeatureFusion(nn.Module):
    def __init__(self, num_classes) -> None:
        super().__init__()
        self.uald = UALD()

        self.base_model = swin_transformer.swin_b(weights="Swin_B_Weights.IMAGENET1K_V1")

        # in_channels = self.base_model.head.in_features + self.uald.model.localNet.down4.out_channels
        in_channels = self.base_model.head.in_features
        self.conv = nn.Conv2d(self.uald.model.localNet.down4.out_channels, in_channels, kernel_size=1, stride=1, bias=False)
        self.base_model.head = torch.nn.Linear(in_channels, num_classes)

        for param in self.uald.parameters():
            param.requires_grad = False


    def forward(self, x: Tensor, x_ = None) -> Tensor:
        if x_ is not None:
            middle_feature = self.uald(x_)['local_middle_feature']
            middle_feature = self.conv(middle_feature)
        else:
            middle_feature = None
        output = self.base_model(x, middle_feature)
        return output