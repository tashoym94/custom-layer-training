import torch.nn as nn
from layers import LearnedAffine


class SmallNet(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden),
            nn.ReLU(),
            LearnedAffine(num_features=hidden),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.net(x)
