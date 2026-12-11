"""Load and normalize the shared one-step opponent prediction samples."""

from pathlib import Path

import numpy as np
import torch
from numpy.lib.npyio import NpzFile

from .features import INPUT_SIZE, LEGACY_INPUT_SIZE, state_features, vehicle_row, vehicle_track_row


def training_rows(ego_states, target_states, target_predictions, *, allow_empty=False):
    """Build the original every-third-frame examples from a recorded run."""
    indices = [i for i in range(0, len(target_states) - 1, 3) if target_predictions[i] is not None]
    if not indices:
        if allow_empty:
            return torch.empty((0, INPUT_SIZE)), torch.empty((0, 5))
        raise ValueError('The run has no frames with a target MPC prediction.')
    ego = torch.tensor([vehicle_track_row(ego_states[i]) for i in indices], dtype=torch.float64)
    target = torch.tensor([vehicle_track_row(target_states[i]) for i in indices], dtype=torch.float64)
    following = torch.tensor([vehicle_row(target_states[i + 1]) for i in indices], dtype=torch.float64)
    return state_features(ego, target).float(), (following - target[:, :5]).float()


def read_training_arrays(path):
    archive = np.load(Path(path).expanduser(), allow_pickle=False)
    if not isinstance(archive, NpzFile):
        raise ValueError('Expected an .npz archive with x and y arrays.')
    with archive:
        return archive['x'], archive['y']


def prepare_training_rows(samples, input_size, output_size, holdout):
    """Use the first rows for validation and normalize with training rows only."""
    x, y = (torch.as_tensor(column, dtype=torch.float32) for column in samples)
    if x.ndim == 2 and x.shape[1] == LEGACY_INPUT_SIZE and input_size == INPUT_SIZE:
        raise ValueError('Re-extract the 11-feature dataset from the raw simulation logs to include ego features.')
    if x.ndim != 2 or y.shape != (len(x), output_size) or x.shape[1] != input_size:
        raise ValueError(f'Expected training arrays with shapes (n, {input_size}) and (n, {output_size}).')
    if not 0 < holdout <= len(x) - 2:
        raise ValueError('The split requires a nonempty holdout and at least two training samples.')

    x_train, y_train = x[holdout:], y[holdout:]
    means_x, means_y = x_train.mean(0, keepdim=True), y_train.mean(0, keepdim=True)
    stds_x, stds_y = x_train.std(0, keepdim=True), y_train.std(0, keepdim=True)
    stds_x = stds_x.masked_fill(stds_x == 0, 1)
    stds_y = stds_y.masked_fill(stds_y == 0, 1)
    x, y = (x - means_x) / stds_x, (y - means_y) / stds_y
    return (x[holdout:], y[holdout:]), (x[:holdout], y[:holdout]), dict(
        means_x=means_x, stds_x=stds_x, means_y=means_y, stds_y=stds_y,
    )
