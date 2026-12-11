"""Training data and the original GP objectives and optimizer settings."""

import math

import gpytorch
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..features import INPUT_SIZE, state_features, vehicle_row, vehicle_track_row
from ..training_data import prepare_training_rows
from .inference import GPController
from .models import ExactGPModel, IndependentMultitaskGPModelApproximate, MultitaskGPModelApproximate


def _samples_to_rows(samples, input_size):
    ego, target, delta = [], [], []
    ego_row = vehicle_track_row if input_size == INPUT_SIZE else vehicle_row
    while (sample := samples.nextSample()) is not None:
        ego.append(ego_row(sample.input[0]))
        target.append(vehicle_track_row(sample.input[1]))
        delta.append(vehicle_row(sample.output))
    size = samples.getNumSamples()
    x, y = torch.zeros(size, input_size), torch.zeros(size, 5)
    if ego:
        x[:len(ego)] = state_features(torch.tensor(ego, dtype=torch.float64),
                                     torch.tensor(target, dtype=torch.float64), input_size=input_size)
        y[:len(ego)] = torch.tensor(delta)
    return x, y


def _prepare(samples, input_size, output_size, holdout):
    rows = samples if isinstance(samples, tuple) else _samples_to_rows(samples, input_size)
    return prepare_training_rows(rows, input_size, output_size, holdout)


def _evaluation_result(controller, posterior, targets):
    mean = controller.outputToReal(posterior.mean)
    stddev = (posterior.variance * controller.stds_y.square()).sqrt()
    return dict(mean=mean.cpu(), stddev=stddev.cpu(), observed=controller.outputToReal(targets).cpu(),
                lower=(mean - 2 * stddev).cpu(), upper=(mean + 2 * stddev).cpu())


class GPControllerApproximate(GPController):
    def __init__(self, sample_generator, model_class=IndependentMultitaskGPModelApproximate,
                 likelihood=None, input_size=INPUT_SIZE, output_size=5, inducing_points=200,
                 enable_GPU=False, *, holdout=150):
        train, validation, stats = _prepare(sample_generator, input_size, output_size, holdout)
        if model_class is IndependentMultitaskGPModelApproximate:
            model = model_class(inducing_points, input_size, output_size)
        elif model_class is MultitaskGPModelApproximate:
            model = model_class(inducing_points, input_size, 16, output_size)
        else:
            raise ValueError('Select an independent or LMC variational GP model.')
        if likelihood is None:
            likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=output_size)
        super().__init__(model, likelihood, input_size, output_size, enable_GPU=enable_GPU, **stats)
        self.train_x, self.train_y = (tensor.to(self.device) for tensor in train)
        self.test_x, self.test_y = (tensor.to(self.device) for tensor in validation)

    def train(self, *, max_epochs=None, on_epoch_end=None):
        """Fit the model and optionally report the one-based epoch and both losses."""
        batch_size = 150 if self.enable_GPU else 100
        train = DataLoader(TensorDataset(self.train_x, self.train_y), batch_size=batch_size, shuffle=True)
        validation = DataLoader(TensorDataset(self.test_x, self.test_y), batch_size=25)
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam([
            {'params': self.model.parameters()}, {'params': self.likelihood.parameters()},
        ], lr=0.005)
        objective = gpytorch.mlls.VariationalELBO(self.likelihood, self.model, num_data=self.train_y.numel())
        lowest_loss, no_progress, epoch = math.inf, 0, 0
        history = []
        while max_epochs is None or epoch < max_epochs:
            train_losses = []
            for features, targets in train:
                optimizer.zero_grad()
                loss = -objective(self.model(features), targets)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.detach())
            with torch.no_grad():
                valid_losses = [-objective(self.model(features), targets) for features, targets in validation]
                train_loss = torch.stack(train_losses).mean(dtype=torch.float64).item()
                valid_loss = torch.stack(valid_losses).mean(dtype=torch.float64).item()
            history.append((train_loss, valid_loss))
            if on_epoch_end is not None:
                on_epoch_end(epoch + 1, train_loss, valid_loss)
            if valid_loss > lowest_loss:
                if no_progress >= 15:
                    break
            else:
                lowest_loss, no_progress = valid_loss, 0
            no_progress += 1
            epoch += 1
        return history

    @torch.no_grad()
    def evaluate(self):
        self.set_evaluation_mode()
        with gpytorch.settings.fast_pred_var():
            if isinstance(self.model, IndependentMultitaskGPModelApproximate):
                # The reference holdout plot applies the likelihood twice, using 50 rows.
                posterior = self.likelihood(self.likelihood(self.model(self.test_x[:50])))
                return _evaluation_result(self, posterior, self.test_y[:50])
            return _evaluation_result(self, self.likelihood(self.model(self.test_x)), self.test_y)


class GPControllerExact(GPController):
    def __init__(self, sample_generator, model_class=ExactGPModel, likelihood=None,
                 input_size=INPUT_SIZE, output_size=5, enable_GPU=False, *, holdout=150):
        train, validation, stats = _prepare(sample_generator, input_size, output_size, holdout)
        train_x, train_y = train
        if model_class is ExactGPModel:
            make_likelihood = likelihood or gpytorch.likelihoods.GaussianLikelihood
            parts = [model_class(train_x, train_y[:, i], make_likelihood()) for i in range(output_size)]
            model = gpytorch.models.IndependentModelList(*parts)
            likelihood = gpytorch.likelihoods.LikelihoodList(*(part.likelihood for part in parts))
        else:
            if likelihood is None:
                likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=output_size)
            model = model_class(train_x, train_y, likelihood)
        super().__init__(model, likelihood, input_size, output_size, enable_GPU=enable_GPU, **stats)
        self.train_x, self.train_y = (tensor.to(self.device) for tensor in train)
        self.test_x, self.test_y = (tensor.to(self.device) for tensor in validation)

    def _predict_tensors(self, inputs):
        if not self.independent:
            return super()._predict_tensors(inputs)
        mean, posterior = self._observation_moments(inputs)
        diagonal = (posterior.variance * self.stds_y.square()).sqrt().flatten()
        return mean, torch.diag(diagonal)

    def train(self, *, iterations=1):
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        if self.independent:
            objective = gpytorch.mlls.SumMarginalLogLikelihood(self.likelihood, self.model)
        else:
            objective = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        history = []
        for _ in range(iterations):
            optimizer.zero_grad()
            if self.independent:
                loss = -objective(self.model(*self.model.train_inputs), self.model.train_targets)
            else:
                loss = -objective(self.model(self.train_x), self.train_y)
            loss.backward()
            optimizer.step()
            history.append(loss.detach().item())
        return history

    @torch.no_grad()
    def evaluate(self):
        self.set_evaluation_mode()
        with gpytorch.settings.fast_pred_var():
            posterior = self._joint(self._observation(self._latent(self.test_x)))
            return _evaluation_result(self, posterior, self.test_y)
