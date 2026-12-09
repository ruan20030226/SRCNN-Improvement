"""Pretrained SRCNN plus a zero-initialized multi-scale attention correction."""
import torch
from torch import nn

from baseline.models import SRCNN


class AttentionCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = SRCNN()
        self.p3 = nn.Conv2d(2, 24, 3, padding=1)
        self.p5 = nn.Conv2d(2, 24, 5, padding=2)
        self.fuse = nn.Conv2d(48, 32, 1)
        self.attn = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(32, 8, 1),
                                  nn.ReLU(), nn.Conv2d(8, 32, 1), nn.Sigmoid())
        self.out = nn.Conv2d(32, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        original = self.base(x)
        t = torch.cat([x, original], dim=1)
        z = torch.relu(self.fuse(torch.cat([torch.relu(self.p3(t)), torch.relu(self.p5(t))], 1)))
        return original + self.out(z * self.attn(z))
