"""Gaussian MLP for the shared one-step opponent state deltas."""

import torch
from torch import nn
from torch.nn import functional as F

from ..features import INPUT_SIZE


OUTPUT_SIZE = 5
MIN_VARIANCE = 1e-6


class GaussianMLP(nn.Module):
    def __init__(self, normalization=None, *, input_size=INPUT_SIZE):
        super().__init__()
        self.input_size = input_size
        self.network = nn.Sequential(nn.Linear(input_size, 64), nn.SiLU(),
                                     nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2 * OUTPUT_SIZE))
        if normalization is None:
            normalization = dict(means_x=torch.zeros(1, input_size), stds_x=torch.ones(1, input_size),
                                 means_y=torch.zeros(1, OUTPUT_SIZE), stds_y=torch.ones(1, OUTPUT_SIZE))
        for name, value in normalization.items():
            self.register_buffer(name, value)

    def forward(self, features):
        """Return Gaussian parameters in normalized delta units."""
        mean, raw_variance = self.network(features).chunk(2, dim=-1)
        return mean, F.softplus(raw_variance) + MIN_VARIANCE

    def distribution(self, features):
        """Return Gaussian parameters in the original delta units."""
        normalized = (features.to(self.means_x) - self.means_x) / self.stds_x
        mean, variance = self(normalized)
        return mean * self.stds_y + self.means_y, variance * self.stds_y.square()
