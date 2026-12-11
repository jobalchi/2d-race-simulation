"""Per-output Matérn kernel alignment from the public KM-DKL implementation."""

import gpytorch
import torch
from torch import nn
from torch.nn import functional as F

from ..dkl.models import OUTPUT_SIZE


class KernelMetricLoss(nn.Module):
    def __init__(self):
        super().__init__()
        batch_shape = torch.Size([OUTPUT_SIZE])
        self.latent_kernel = gpytorch.kernels.MaternKernel(nu=1.5, batch_shape=batch_shape)
        self.output_kernel = gpytorch.kernels.MaternKernel(
            nu=1.5, batch_shape=batch_shape, lengthscale_constraint=gpytorch.constraints.Interval(0.01, 1.0))

    def forward(self, latent, targets):
        target_by_output = targets.T.unsqueeze(-1)
        latent_similarity = self.latent_kernel(latent).to_dense()
        output_similarity = self.output_kernel(target_by_output).to_dense()
        distance_loss = (latent_similarity - output_similarity).square().mean(dim=(-2, -1)).sum()
        lengthscale_loss = torch.log(self.output_kernel.lengthscale / (self.latent_kernel.lengthscale + 1e-12)).sum()
        spread_penalty = 0.1 * F.relu(10 * (latent.std() - 3.0))
        return distance_loss + 0.05 * lengthscale_loss + spread_penalty
