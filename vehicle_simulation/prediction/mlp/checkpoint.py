"""Store MLP weights and their feature and target normalization buffers."""

from pathlib import Path

import torch

from vehicle_simulation.common.files import atomic_output

from .models import GaussianMLP


def save_checkpoint(model, path):
    path = Path(path).expanduser()
    with atomic_output(path) as stream:
        torch.save(dict(model_type='gaussian_mlp', version=1, state_dict=model.state_dict()), stream)
    return path


def load_checkpoint(path, device='cpu'):
    record = torch.load(Path(path).expanduser(), map_location='cpu', weights_only=True)
    if not isinstance(record, dict) or record.get('model_type') != 'gaussian_mlp' or record.get('version') != 1:
        raise ValueError('Expected a Gaussian MLP checkpoint.')
    weights = record['state_dict']
    model = GaussianMLP(input_size=weights['means_x'].shape[-1])
    model.load_state_dict(weights)
    return model.to(device).eval()
