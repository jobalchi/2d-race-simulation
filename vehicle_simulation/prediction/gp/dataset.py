"""Record training runs and extract GP training rows from their logs."""

from dataclasses import dataclass
from pathlib import Path
import pickle
import random

import numpy as np

from vehicle_simulation.common.files import atomic_output
from vehicle_simulation.simulation.training_scenario import ScenarioDefinition


@dataclass
class SimulationLog:
    scenario_def: ScenarioDefinition
    ego_states: list
    tar_states: list
    ego_preds: list
    tar_preds: list

    @property
    def N(self):
        return len(self.ego_states)


def save_simulation_log(path, log):
    with atomic_output(Path(path)) as stream:
        pickle.dump(log, stream, protocol=pickle.HIGHEST_PROTOCOL)


class _SimulationLogReader(pickle.Unpickler):
    """Resolve the data classes used by trusted logs from the original package."""

    def find_class(self, module, name):
        if module == 'barcgp.common.utils.scenario_utils':
            if name == 'SimData':
                return SimulationLog
            if name == 'ScenarioDefinition':
                return ScenarioDefinition
        if module in {'barcgp.common.pytypes', 'barcgp.common.tracks.track_lib',
                      'barcgp.common.tracks.radius_arclength_track'}:
            module = module.replace('barcgp.', 'vehicle_simulation.', 1)
        return super().find_class(module, name)


def load_training_rows(directory, *, randomize=True, seed=None):
    """Extract training rows from trusted curve/chicane logs, with a global shuffle."""
    import torch

    from ..training_data import training_rows

    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise ValueError(f'The training log directory does not exist: {directory}')
    files = [path for track_type in ('curve', 'chicane')
             for path in sorted((directory / track_type).glob('*.pkl'))]
    batches = []
    for path in files:
        with path.open('rb') as stream:
            log = _SimulationLogReader(stream).load()
        rows = training_rows(log.ego_states[:log.N], log.tar_states[:log.N], log.tar_preds, allow_empty=True)
        if len(rows[0]):
            batches.append(rows)
    if not batches:
        raise ValueError(f'No eligible GP training frames in the curve/chicane logs under {directory}.')
    feature_batches, target_batches = zip(*batches)
    x, y = torch.cat(feature_batches), torch.cat(target_batches)
    if randomize:
        order = list(range(len(x)))
        random.Random(seed).shuffle(order)
        indices = torch.tensor(order)
        x, y = x[indices], y[indices]
    return x, y


def save_training_rows(path, x, y):
    path = Path(path).expanduser()
    if path.suffix.lower() != '.npz':
        raise ValueError('The GP training data path must end in .npz.')
    with atomic_output(path.resolve()) as stream:
        np.savez_compressed(stream, x=x.numpy(), y=y.numpy())
    return len(x)


class GPTrainingRecorder:
    def __init__(self, track):
        self.track = track
        self.ego_states = []
        self.target_states = []
        self.target_plans = []

    def record_frame(self, ego_state, target_state, *, target_plan_available=False):
        """Record the states before applying the input chosen for this frame."""
        target = target_state.copy()
        self.track.update_curvature(target)
        self.ego_states.append(ego_state.copy())
        self.target_states.append(target)
        # The original sampler only checks for the presence of a target plan.
        self.target_plans.append(True if target_plan_available else None)

    def save(self, path):
        """Write float32 input and target arrays and return the number of rows."""
        from ..training_data import training_rows

        x, y = training_rows(self.ego_states, self.target_states, self.target_plans)
        return save_training_rows(path, x, y)
