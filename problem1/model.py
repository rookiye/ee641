import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleDetector(nn.Module):
    def __init__(self, num_classes=3, num_anchors=3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        out_ch = num_anchors * (4 + 1 + num_classes)  
        self.head1 = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, out_ch, 1)
        )
        self.head2 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, out_ch, 1)
        )
        self.head3 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, out_ch, 1)
        )

    def forward(self, x):
        x1 = self.block1(x)   # [B, 64, 112, 112]
        x2 = self.block2(x1)  # [B, 128, 56, 56]
        x3 = self.block3(x2)  # [B, 256, 28, 28]
        x4 = self.block4(x3)  # [B, 512, 14, 14]

        y1 = self.head1(x2)   # Scale 1: 56x56
        y2 = self.head2(x3)   # Scale 2: 28x28
        y3 = self.head3(x4)   # Scale 3: 14x14

        return [y1, y2, y3]