import torch
import torch.nn as nn
import torchvision.models as tvm

class BEVBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = tvm.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 448)
            feat = self.backbone(dummy)
            c = feat.shape[1]

        # Simple BEV head
        self.head = nn.Sequential(
            nn.Conv2d(c, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(size=(100, 100), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, img):
        feat = self.backbone(img)
        logits = self.head(feat)
        return logits