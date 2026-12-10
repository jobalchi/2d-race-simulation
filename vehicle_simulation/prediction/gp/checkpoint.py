"""Save tensor-only checkpoints and load explicitly trusted legacy models."""

import io
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import gpytorch
import torch

from . import models
from .inference import GPController


MODEL_TYPES = {cls.__name__: cls for cls in (
    models.ExactGPModel, models.MultitaskGPModel, models.MultitaskGPModelApproximate,
    models.IndependentMultitaskGPModelApproximate,
)}


class _LegacyModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.endswith('.prediction.gpytorch_models') and name in MODEL_TYPES:
            return MODEL_TYPES[name]
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda data: torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
        return super().find_class(module, name)


def _model_spec(controller):
    model = controller.model
    spec = {'type': type(model).__name__}
    if isinstance(model, gpytorch.models.IndependentModelList):
        spec['train_x'] = model.models[0].train_inputs[0].detach().cpu()
        spec['train_y'] = torch.stack([part.train_targets for part in model.models], dim=-1).detach().cpu()
    elif isinstance(model, gpytorch.models.ExactGP):
        spec['train_x'] = model.train_inputs[0].detach().cpu()
        spec['train_y'] = model.train_targets.detach().cpu()
    elif type(model).__name__ in MODEL_TYPES:
        inducing = model.variational_strategy.base_variational_strategy.inducing_points
        spec['inducing_count'] = inducing.shape[-2]
        spec['latents'] = inducing.shape[0]
    else:
        raise ValueError(f'Unsupported GP model type: {type(model).__name__}')
    return spec


def save_checkpoint(controller, path):
    path = Path(path).expanduser()
    if path.suffix == '.pkl':
        raise ValueError('Save tensor checkpoints with a .pt extension.')
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        'version': 1,
        'input_size': controller.input_size,
        'output_size': controller.output_size,
        'model_spec': _model_spec(controller),
        'model_state': controller.model.state_dict(),
        'likelihood_state': controller.likelihood.state_dict(),
        'likelihood_options': {
            'rank': getattr(controller.likelihood, 'rank', 0),
            'has_global_noise': getattr(controller.likelihood, 'has_global_noise', True),
            'has_task_noise': getattr(controller.likelihood, 'has_task_noise', True),
        },
    }
    for name in ('means_x', 'stds_x', 'means_y', 'stds_y'):
        record[name] = getattr(controller, name).detach().cpu()
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            torch.save(record, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def restore_checkpoint(data):
    if data.get('version') != 1:
        raise ValueError('Unsupported GP checkpoint version.')
    spec, tasks = data['model_spec'], data['output_size']
    kind = spec['type']
    if kind == 'IndependentModelList':
        parts = [models.ExactGPModel(spec['train_x'], spec['train_y'][:, task],
                                    gpytorch.likelihoods.GaussianLikelihood()) for task in range(tasks)]
        model = gpytorch.models.IndependentModelList(*parts)
        likelihood = gpytorch.likelihoods.LikelihoodList(*(part.likelihood for part in parts))
    else:
        cls = MODEL_TYPES[kind]
        likelihood = (gpytorch.likelihoods.GaussianLikelihood() if kind == 'ExactGPModel' else
                      gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=tasks, **data['likelihood_options']))
        if 'train_x' in spec:
            model = cls(spec['train_x'], spec['train_y'], likelihood)
        elif kind == 'MultitaskGPModelApproximate':
            model = cls(spec['inducing_count'], data['input_size'], spec['latents'], tasks)
        else:
            model = cls(spec['inducing_count'], data['input_size'], tasks)

    dtype = data['means_x'].dtype
    model.to(dtype=dtype).load_state_dict(data['model_state'])
    likelihood.to(dtype=dtype).load_state_dict(data['likelihood_state'])
    return model, likelihood


class GPControllerTrained(GPController):
    def __init__(self, name=None, enable_GPU=False, model=None, *, trusted_legacy=False):
        if model is None:
            if name is None:
                raise ValueError('Provide a trained GP checkpoint or an in-memory model record.')
            path = Path(name).expanduser()
            if path.suffix == '.pkl':
                if not trusted_legacy:
                    raise ValueError('Set trusted_legacy=True to load a trusted legacy .pkl model.')
                with path.open('rb') as stream:
                    model = _LegacyModelUnpickler(stream).load()
            else:
                model = torch.load(path, weights_only=True, map_location='cpu')
        if 'model_state' in model:
            gp, likelihood = restore_checkpoint(model)
            options = {name: model[name] for name in ('means_x', 'stds_x', 'means_y', 'stds_y')}
            sizes = model['input_size'], model['output_size']
        else:
            gp, likelihood = model['model'], model['likelihood']
            options = dict(means_x=model['mean_x'], stds_x=model['std_x'], means_y=model['mean_y'], stds_y=model['std_y'])
            sizes = model['in_size'], model['out_size']
        super().__init__(gp, likelihood, *sizes, **options, enable_GPU=enable_GPU)
