"""Fit conditional means and variances with Gaussian negative log likelihood."""

import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ..training_data import prepare_training_rows
from .models import GaussianMLP, INPUT_SIZE, OUTPUT_SIZE


def train_mlp(samples, *, holdout=150, max_epochs=100, device='cpu', on_epoch_end=None):
    if max_epochs < 1:
        raise ValueError('Train for at least one epoch.')
    training, validation, stats = prepare_training_rows(samples, INPUT_SIZE, OUTPUT_SIZE, holdout)
    if not all(torch.isfinite(rows).all() for rows in (*training, *validation)):
        raise ValueError('All training and validation rows must be finite.')

    train_batches = DataLoader(TensorDataset(*(rows.to(device) for rows in training)), batch_size=128, shuffle=True)
    valid_batches = DataLoader(TensorDataset(*(rows.to(device) for rows in validation)), batch_size=128)
    model = GaussianMLP(stats).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss, best_state, stale_epochs = math.inf, None, 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_sum = torch.zeros((), device=device)
        for features, targets in train_batches:
            optimizer.zero_grad()
            mean, variance = model(features)
            loss = F.gaussian_nll_loss(mean, targets, variance)
            loss.backward()
            optimizer.step()
            train_sum += loss.detach() * len(features)

        model.eval()
        valid_sum = torch.zeros((), device=device)
        with torch.no_grad():
            for features, targets in valid_batches:
                mean, variance = model(features)
                valid_sum += F.gaussian_nll_loss(mean, targets, variance) * len(features)

        train_loss = train_sum.item() / len(train_batches.dataset)
        valid_loss = valid_sum.item() / len(valid_batches.dataset)
        if not (math.isfinite(train_loss) and math.isfinite(valid_loss)):
            raise RuntimeError(f'Training produced a non-finite loss at epoch {epoch}.')
        history.append((train_loss, valid_loss))
        if on_epoch_end is not None:
            on_epoch_end(epoch, train_loss, valid_loss)
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 15:
                break

    model.load_state_dict(best_state)
    return model, history
