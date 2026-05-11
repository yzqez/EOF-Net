import torch
import torch.nn as nn

class DetailEnhancer(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.local_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, 1, 1),
            nn.Sigmoid()
        )
        self.edge_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, in_channels, 1)
        )

    def forward(self, x):
        edge_feat = self.edge_conv(x)  # Lower Branch: explicit edge injection
        att_map = self.local_att(x)  # Upper Branch: adaptive detail attention
        return x * (1 + att_map) + edge_feat