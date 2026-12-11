"""Shared optimizer and validation loop for DKL and KM-DKL."""

import math

import gpytorch
import torch
from torch.utils.data import DataLoader, TensorDataset

from .models import DeepKernelModel, OUTPUT_SIZE


def train_model(training, validation, *, device, epochs, batch_size, metric=None, on_epoch=None):
    model = DeepKernelModel().to(device)
    train_x, train_y = training
    for values, mean, std in ((train_x, model.means_x, model.stds_x), (train_y, model.means_y, model.stds_y)):
        mean.copy_(values.mean(dim=0, keepdim=True))
        scale = values.std(dim=0, keepdim=True)
        std.copy_(scale.masked_fill(scale == 0, 1))

    # Start the sparse GP in the encoder's actual feature space.
    inducing = model.gp.variational_strategy.base_variational_strategy.inducing_points
    count = inducing.shape[-2]
    indices = torch.randperm(len(train_x)).repeat(math.ceil(count / len(train_x)))[:count]
    with torch.no_grad():
        inducing.copy_(model.encode(train_x[indices].to(device)))

    train_batches = DataLoader(TensorDataset(*training), batch_size=batch_size, shuffle=True)
    validation_batches = DataLoader(TensorDataset(*validation), batch_size=batch_size)
    groups = [dict(params=model.encoder.parameters(), weight_decay=1e-9),
              dict(params=model.gp.parameters()), dict(params=model.likelihood.parameters())]
    if metric is not None:
        groups.append(dict(params=metric.to(device).parameters(), lr=0.01))
    optimizer = torch.optim.Adam(groups, lr=0.005)
    objective = gpytorch.mlls.VariationalELBO(model.likelihood, model.gp, num_data=len(train_x) * OUTPUT_SIZE)

    best_loss = math.inf
    best_epoch = 0
    best_weights = None
    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = 0.0
        for history, changes in train_batches:
            optimizer.zero_grad(set_to_none=True)
            latent = model.encode(history.to(device))
            targets = (changes.to(device) - model.means_y) / model.stds_y
            loss = -objective(model.gp(latent), targets)
            if metric is not None:
                loss = loss + metric(latent, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch}.')
            loss.backward()
            optimizer.step()
            train_sum += loss.detach().item() * len(history)

        model.eval()
        valid_sum = 0.0
        with torch.no_grad():
            for history, changes in validation_batches:
                targets = (changes.to(device) - model.means_y) / model.stds_y
                valid_sum -= objective(model(history.to(device)), targets).item() * len(history)

        valid_loss = valid_sum / len(validation[0])
        if not math.isfinite(valid_loss):
            raise RuntimeError(f'Non-finite validation loss at epoch {epoch}.')
        if on_epoch is not None:
            on_epoch(epoch, train_sum / len(train_x), valid_loss)
        if valid_loss < best_loss:
            best_epoch, best_loss = epoch, valid_loss
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        if epoch - best_epoch >= 15:
            break

    model.load_state_dict(best_weights)
    return model.eval(), best_epoch, best_loss
