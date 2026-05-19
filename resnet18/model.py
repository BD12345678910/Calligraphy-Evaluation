"""ResNet18 backbone + 4 hand-crafted scalar features → 1-dim score."""
import torch
import torch.nn as nn
from torchvision.models import resnet18


class ResNet18WithExtra(nn.Module):
    """ResNet18 backbone concatenated with 4 hand-crafted features.

    Inputs
    ------
    x_img  : grayscale tensor, shape (B, 1, H, W)
    x_feat : 4-D feature tensor (f2, f6, f19, f21), shape (B, 4)

    Output
    ------
    y : predicted score, shape (B, 1), range roughly [0, 100]
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.backbone = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.feature_dim = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Identity()
        self.fc = nn.Linear(self.feature_dim + 4, 1)

    def forward(self, x_img: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        img_feat = self.backbone(x_img)
        out = torch.cat([img_feat, x_feat], dim=1)
        return self.fc(out)
