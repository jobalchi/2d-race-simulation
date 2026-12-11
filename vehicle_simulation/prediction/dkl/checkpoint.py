"""Store and load tensor checkpoints for both Deep Kernel Learning variants."""

from pathlib import Path

import torch

from vehicle_simulation.common.files import atomic_output

from .models import DeepKernelModel


def save_checkpoint(model, path, *, kind):
    path = Path(path).expanduser()
    with atomic_output(path) as stream:
        torch.save(dict(version=1, model_type=kind, state_dict=model.state_dict()), stream)
    return path


def load_checkpoint(path, *, kind, device='cpu'):
    record = torch.load(Path(path).expanduser(), weights_only=True, map_location='cpu')
    if not isinstance(record, dict) or record.get('version') != 1 or record.get('model_type') != kind:
        raise ValueError(f'Expected a {kind.upper()} checkpoint.')
    model = DeepKernelModel()
    model.load_state_dict(record['state_dict'])
    return model.to(device).eval()
