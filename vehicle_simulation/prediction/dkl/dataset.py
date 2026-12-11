"""Build chronological opponent-prediction windows from recorded scenarios."""

from pathlib import Path
import random

import torch

from vehicle_simulation.simulation.training_log import load_simulation_log

from ..features import state_features, vehicle_track_row
from .models import HISTORY_STEPS


def history_rows(log):
    """Use the same label frames as GP/MLP, including nine prior observations."""
    indices = torch.tensor([i for i in range(0, log.N - 1, 3)
                            if i >= HISTORY_STEPS - 1 and log.tar_preds[i] is not None], dtype=torch.long)
    if not len(indices):
        return None

    ego = torch.tensor([vehicle_track_row(state) for state in log.ego_states[:log.N]], dtype=torch.float64)
    target = torch.tensor([vehicle_track_row(state) for state in log.tar_states[:log.N]], dtype=torch.float64)
    features = state_features(ego, target).float()
    histories = features.unfold(0, HISTORY_STEPS, 1)[indices - HISTORY_STEPS + 1]
    changes = (target[indices + 1, :5] - target[indices, :5]).float()
    return histories.contiguous(), changes


def load_history_split(log_dir, *, validation_logs, seed):
    """Split by scenario before batching, keeping overlapping windows together."""
    directory = Path(log_dir).expanduser()
    if not directory.is_dir():
        raise ValueError(f'The training log directory does not exist: {directory}')
    files = [path for kind in ('curve', 'chicane') for path in sorted((directory / kind).glob('*.pkl'))]
    batches = []
    for path in files:
        rows = history_rows(load_simulation_log(path, refresh_curvature=True))
        if rows is None:
            continue
        if any(not torch.isfinite(column).all() for column in rows):
            raise ValueError(f'Non-finite training data in {path}.')
        batches.append(rows)

    if len(batches) < 2:
        raise ValueError(f'At least two logs with usable training windows are required under {directory}.')
    if not 0 < validation_logs < len(batches):
        raise ValueError(f'Validation needs between 1 and {len(batches) - 1} of the {len(batches)} eligible logs.')
    random.Random(seed).shuffle(batches)
    validation = tuple(torch.cat(column) for column in zip(*batches[:validation_logs]))
    training = tuple(torch.cat(column) for column in zip(*batches[validation_logs:]))
    if len(training[0]) < 2:
        raise ValueError('At least two training windows are required.')
    return training, validation
