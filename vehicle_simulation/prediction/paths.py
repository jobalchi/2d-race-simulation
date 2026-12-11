"""Locations for shared prediction data and model-specific checkpoints."""

from pathlib import Path


def _project_root():
    cwd = Path.cwd()
    source_root = Path(__file__).resolve().parents[2]
    for root in (cwd, *cwd.parents, cwd / 'vehicle_simulation', source_root):
        if (root / 'pyproject.toml').is_file() and (root / 'vehicle_simulation/prediction/paths.py').is_file():
            return root
    return None


def default_sample_path():
    root = _project_root() or Path.cwd()
    return root / 'training_data' / 'samples' / 'opponent-ego-data.npz'


def default_checkpoint_path(predictor):
    root = _project_root()
    directory = root / 'vehicle_simulation' / 'prediction' if root is not None else Path.cwd()
    return directory / predictor / 'checkpoints' / 'opponent-ego.pt'
