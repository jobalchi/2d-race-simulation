"""Condition the frozen DKL posterior on batches of real observations."""

import gpytorch
import torch


class _OnlineGP(gpytorch.models.ExactGP):
    """Use the offline variational posterior as the prior for online data."""

    def __init__(self, model, inputs, targets):
        # The checkpoint's independent tasks have both shared and task-specific noise.
        noise = model.likelihood.noise + model.likelihood.task_noises
        likelihood = gpytorch.likelihoods.GaussianLikelihood(batch_shape=noise.shape).to(noise)
        likelihood.noise = noise.unsqueeze(-1)
        super().__init__(inputs[:, :0], targets[:, :0], likelihood)
        self.offline_gp = model.gp

    def forward(self, x):
        # Keep the five outputs in the batch dimension for ExactGP conditioning.
        return self.offline_gp.variational_strategy.base_variational_strategy(x)


@torch.no_grad()
def condition_on_batch(model, fantasy_model, histories, changes):
    targets = ((model.means_y.new_tensor(changes) - model.means_y) / model.stds_y).T.contiguous()
    inputs = model.encode(histories).expand(targets.size(0), -1, -1)
    # The first batch starts with zero online rows. Materialize that small joint
    # covariance because lazy sparse slicing cannot handle an empty cross block.
    with gpytorch.settings.trace_mode(fantasy_model is None):
        if fantasy_model is None:
            fantasy_model = _OnlineGP(model, inputs, targets).eval().requires_grad_(False)
            fantasy_model(inputs[:, :1])  # Prime the prediction cache without adding observations.
        return fantasy_model.get_fantasy_model(inputs, targets)
