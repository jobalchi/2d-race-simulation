"""Multiscale causal CNN and sparse variational GP from the KM-DKL reference."""

import gpytorch
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from ..features import INPUT_SIZE
from ..gp.models import IndependentMultitaskGPModelApproximate


HISTORY_STEPS = 10
OUTPUT_SIZE = 5
LATENT_SIZE = 8
INDUCING_POINTS = 100


class CausalCNNEncoder(nn.Module):
    """Encode a feature-by-time window into the reference's policy embedding."""

    kernel_sizes = (3, 5, 7, 9)

    def __init__(self):
        super().__init__()
        channels = 50
        self.conv1 = weight_norm(nn.Conv1d(INPUT_SIZE, channels, 1))
        self.conv2 = weight_norm(nn.Conv1d(channels, channels, 1))
        self.residual = weight_norm(nn.Conv1d(INPUT_SIZE, channels, 1))
        self.scales = nn.ModuleList(nn.Conv1d(channels, LATENT_SIZE, size) for size in self.kernel_sizes)

    def forward(self, history):
        encoded = F.gelu(self.conv2(F.gelu(self.conv1(history)))) + self.residual(history)
        # Only the final causal output of each scale enters the GP. Its receptive
        # field fits in the window, so earlier padded outputs can be skipped.
        final = [layer(encoded[..., -size:]).squeeze(-1) for size, layer in zip(self.kernel_sizes, self.scales)]
        return torch.stack(final).mean(dim=0)


class DeepKernelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CausalCNNEncoder()
        self.gp = IndependentMultitaskGPModelApproximate(INDUCING_POINTS, LATENT_SIZE, OUTPUT_SIZE)
        self.likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=OUTPUT_SIZE)
        self.register_buffer('means_x', torch.zeros(1, INPUT_SIZE, HISTORY_STEPS))
        self.register_buffer('stds_x', torch.ones(1, INPUT_SIZE, HISTORY_STEPS))
        self.register_buffer('means_y', torch.zeros(1, OUTPUT_SIZE))
        self.register_buffer('stds_y', torch.ones(1, OUTPUT_SIZE))

    def encode(self, history):
        return self.encoder((history.to(self.means_x) - self.means_x) / self.stds_x)

    def forward(self, history):
        return self.gp(self.encode(history))
