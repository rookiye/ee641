import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn_relu(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = conv_bn_relu(1, 32)
        self.c2 = conv_bn_relu(32, 64)
        self.c3 = conv_bn_relu(64, 128)
        self.c4 = conv_bn_relu(128, 256)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.c1(x)     
        x = self.pool(x)   
        x = self.c2(x)
        x = self.pool(x)   
        f2 = x              
        x = self.c3(x)
        x = self.pool(x)    # 16x16
        f3 = x              
        x = self.c4(x)
        x = self.pool(x)    # 8x8 

        return f2, f3, x    # f2:[B,64,32,32], f3:[B,128,16,16], x:[B,256,8,8]


class HeatmapNet(nn.Module):
    def __init__(self, num_keypoints=5):
        super().__init__()
        self.k = num_keypoints
        self.enc = Encoder()
        self.d4 = nn.Sequential(nn.ConvTranspose2d(256, 128, 2, stride=2),
                                nn.BatchNorm2d(128), nn.ReLU(inplace=True))  # 8->16
        self.d3 = nn.Sequential(nn.ConvTranspose2d(256, 64, 2, stride=2),
                                nn.BatchNorm2d(64), nn.ReLU(inplace=True))   # 16->32
        self.d2 = nn.Sequential(nn.ConvTranspose2d(128, 32, 2, stride=2),
                                nn.BatchNorm2d(32), nn.ReLU(inplace=True))   # 32->64
        self.out = nn.Conv2d(32, self.k, 1)

    def forward(self, x):
        f2, f3, f4 = self.enc(x)     # f2:[B,64,32,32], f3:[B,128,16,16], f4:[B,256,8,8]
        y = self.d4(f4)              # [B,128,16,16]
        y = torch.cat([y, f3], 1)    # [B,256,16,16]
        y = self.d3(y)               # [B,64,32,32]
        y = torch.cat([y, f2], 1)    # [B,128,32,32]
        y = self.d2(y)               # [B,32,64,64]
        y = self.out(y)              # [B,k,64,64]
        return y

class RegressionNet(nn.Module):
    def __init__(self, num_keypoints=5):
        super().__init__()
        self.k = num_keypoints
        self.enc = Encoder()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, self.k * 2)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        _, _, f4 = self.enc(x)             # [B,256,8,8]
        z = self.gap(f4).flatten(1)        # [B,256]
        z = F.relu(self.fc1(z)); z = self.drop(z)
        z = F.relu(self.fc2(z)); z = self.drop(z)
        z = torch.sigmoid(self.fc3(z))     # [B, 2k] in [0,1]
        return z
