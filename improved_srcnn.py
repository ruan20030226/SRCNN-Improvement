"""Stepwise experimental SRCNN components; training is required."""
import torch
from torch import nn


class MultiScaleSRCNN(nn.Module):
    """Parallel 3x3 and 5x5 features followed by image reconstruction."""

    def __init__(self, channels=32):
        super().__init__()
        self.branch3 = nn.Conv2d(1, channels, 3, padding=1)
        self.branch5 = nn.Conv2d(1, channels, 5, padding=2)
        self.fuse = nn.Conv2d(channels * 2, 32, 1)
        self.reconstruct = nn.Conv2d(32, 1, 5, padding=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        features = torch.cat((self.relu(self.branch3(x)),
                              self.relu(self.branch5(x))), dim=1)
        return self.reconstruct(self.relu(self.fuse(features)))


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.weights = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                     nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, features):
        return features * self.weights(features)


class NoAttentionSRCNN(MultiScaleSRCNN):
    """Ablation: multi-scale and residual without channel attention."""

    def forward(self, x):
        features = torch.cat((self.relu(self.branch3(x)),
                              self.relu(self.branch5(x))), dim=1)
        return x + self.reconstruct(self.relu(self.fuse(features)))


class AttentionResidualSRCNN(MultiScaleSRCNN):
    """Multi-scale features with channel attention and a global residual."""

    def __init__(self, channels=32):
        super().__init__(channels)
        self.attention = ChannelAttention(32)

    def forward(self, x):
        features = torch.cat((self.relu(self.branch3(x)),
                              self.relu(self.branch5(x))), dim=1)
        features = self.attention(self.relu(self.fuse(features)))
        return x + self.reconstruct(features)


class SobelGradient(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 4
        self.register_buffer('kernels', torch.stack((kernel, kernel.t())).unsqueeze(1))

    def forward(self, x):
        return nn.functional.conv2d(nn.functional.pad(x, (1, 1, 1, 1), mode='replicate'), self.kernels)


class EdgeAdaptiveSRCNN(AttentionResidualSRCNN):
    def __init__(self, channels=32):
        super().__init__(channels)
        self.sobel = SobelGradient()

    def forward(self, x):
        features = torch.cat((self.relu(self.branch3(x)), self.relu(self.branch5(x))), dim=1)
        features = self.attention(self.relu(self.fuse(features)))
        gradient = self.sobel(x)
        magnitude = torch.sqrt(gradient.square().sum(dim=1, keepdim=True) + 1e-8)
        gate = 1.0 + 0.5 * magnitude.clamp(0, 1)
        return x + gate * self.reconstruct(features)


class MSEEdgeLoss(nn.Module):
    def __init__(self, edge_weight=0.1):
        super().__init__()
        self.edge_weight = edge_weight
        self.sobel = SobelGradient()

    def forward(self, output, target):
        mse = nn.functional.mse_loss(output, target)
        edge = nn.functional.l1_loss(self.sobel(output), self.sobel(target))
        return mse + self.edge_weight * edge


class QualityBlock(nn.Module):
    """Residual feature block used in experimental quality model E."""

    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.att = ChannelAttention(channels)

    def forward(self, x):
        return x + 0.1 * self.att(self.conv2(torch.relu(self.conv1(x))))


class QualitySRCNN(nn.Module):
    """Larger multi-scale residual model with channel attention (candidate E)."""

    def __init__(self):
        super().__init__()
        self.b3 = nn.Conv2d(1, 32, 3, padding=1)
        self.b5 = nn.Conv2d(1, 32, 5, padding=2)
        self.fuse = nn.Conv2d(64, 64, 1)
        self.blocks = nn.Sequential(*[QualityBlock() for _ in range(3)])
        self.out = nn.Conv2d(64, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        f = torch.cat((torch.relu(self.b3(x)), torch.relu(self.b5(x))), 1)
        return x + self.out(self.blocks(torch.relu(self.fuse(f))))


class QualityGate(nn.Module):
    """Apply input Sobel magnitude to the candidate's residual correction."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.sobel = SobelGradient()

    def forward(self, x):
        gradient = self.sobel(x)
        magnitude = torch.sqrt(gradient.square().sum(dim=1, keepdim=True) + 1e-8)
        return x + (1 + 0.5 * magnitude.clamp(0, 1)) * (self.base(x) - x)
