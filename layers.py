import torch
import torch.nn as nn


class LearnedAffine(nn.Module):
    """
    Learned affine transform: y = x * scale + bias
    """

    def __init__(self, num_features: int, feature_dim: int = 1):
        super().__init__()
        self.num_features = num_features
        self.feature_dim = feature_dim

        self.scale = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        shape = [1] * x.ndim
        shape[self.feature_dim] = -1
        return x * self.scale.view(*shape) + self.bias.view(*shape)
