"""One-step GP inference and the original multi-step prediction methods."""

import array
import math

import gpytorch
import torch

from vehicle_simulation.common.pytypes import VehiclePrediction

from ..features import INPUT_SIZE, TrackCurvature, ego_trajectory, state_features, target_row, vehicle_row, vehicle_track_row


def _as_array(series):
    return array.array('d', series.tolist())


def _prediction(trajectory, spread=None, t=None, *, packed=True):
    trajectory = trajectory.detach().cpu()
    columns = [_as_array(column) if packed else column.tolist() for column in trajectory.T[:4]]
    sey_cov = None
    if spread is not None:
        diagonals = torch.diag_embed(spread.detach().cpu()).flatten(start_dim=1)
        sey_cov = _as_array(diagonals.flatten()) if packed else list(diagonals.numpy())
    return VehiclePrediction(t=t, s=columns[0], x_tran=columns[1], e_psi=columns[2],
                             v_long=columns[3], sey_cov=sey_cov)


class GPController:
    """GP state changes on the model device, with float64 trajectory accumulation."""

    def __init__(self, model, likelihood, input_size=INPUT_SIZE, output_size=5, *,
                 means_x=None, stds_x=None, means_y=None, stds_y=None, enable_GPU=False):
        if enable_GPU is None:
            enable_GPU = torch.cuda.is_available()
        elif enable_GPU and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested for GP prediction, but PyTorch cannot access it.')
        self.device = torch.device('cuda' if enable_GPU else 'cpu')
        self.enable_GPU = enable_GPU
        self.input_size, self.output_size = input_size, output_size
        self.model = model.to(self.device)
        self.likelihood = likelihood.to(self.device)
        self.model_class = type(model)
        self.independent = isinstance(model, gpytorch.models.IndependentModelList)
        self.dtype = next(model.parameters()).dtype
        self.means_x = self._normalizer(means_x, input_size, 0)
        self.stds_x = self._normalizer(stds_x, input_size, 1)
        self.means_y = self._normalizer(means_y, output_size, 0)
        self.stds_y = self._normalizer(stds_y, output_size, 1)

    def _normalizer(self, value, size, default):
        if value is None:
            return torch.full((1, size), default, dtype=self.dtype, device=self.device)
        return torch.as_tensor(value, dtype=self.dtype, device=self.device).reshape(1, size)

    def _state_tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float64, device=self.device)

    def standardize(self, features):
        return (features.to(device=self.device, dtype=self.dtype) - self.means_x) / self.stds_x

    def outputToReal(self, output):
        return output * self.stds_y + self.means_y

    def _features(self, ego, target):
        return state_features(ego, target, input_size=self.input_size)

    def _ego_trajectory(self, state, plan, curvature):
        return ego_trajectory(self._state_tensor(vehicle_row(state)), plan, self.device,
                              curvature=curvature if self.input_size == INPUT_SIZE else None,
                              lookahead_step=state.lookahead.dl)

    def state_to_tensor(self, ego_state, tv_state):
        return self.state_to_tensor_vec(vehicle_track_row(ego_state), target_row(tv_state))

    def state_to_tensor_vec(self, ego_state, tv_state):
        return self._features(self._state_tensor(ego_state), self._state_tensor(tv_state)).to(self.dtype)

    def _states_to_features(self, ego_states, target_states):
        ego = self._state_tensor([vehicle_track_row(state) for state in ego_states])
        target = self._state_tensor([target_row(state) for state in target_states])
        return self._features(ego, target)

    def convert_to_tensor(self, sample):
        ego, target = sample.input
        return self.state_to_tensor(ego, target), self._state_tensor(vehicle_row(sample.output)).to(self.dtype)

    def set_evaluation_mode(self):
        self.model.eval()
        self.likelihood.eval()

    def _latent(self, normalized):
        if self.independent:
            return self.model(*([normalized] * self.output_size))
        return self.model(normalized)

    def _observation(self, latent):
        if self.independent:
            return self.likelihood(*latent)
        return self.likelihood(latent)

    def _joint(self, distributions):
        if self.independent:
            return gpytorch.distributions.MultitaskMultivariateNormal.from_independent_mvns(distributions)
        return distributions

    def _one_step(self, features):
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            latent = self._latent(self.standardize(features))
            observation = self._joint(self._observation(latent))
            return self.outputToReal(observation.mean), self._joint(latent).covariance_matrix

    def _predict_tensors(self, inputs):
        mean, covariance = self._one_step(inputs)
        # The single-step legacy path uses latent covariance and a diagonal scale.
        covariance = covariance * torch.diag(self.stds_y[0].square().repeat(len(mean)))
        return mean, covariance

    def predict(self, inputs):
        mean, covariance = self._predict_tensors(inputs)
        return mean, covariance.detach().cpu().numpy()

    def get_single_prediction(self, ego_state, target_state):
        return self.predict(self.state_to_tensor(ego_state, target_state)[None])

    def _sample_features(self, features, mode, *, repeats=1):
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            latent = self._latent(self.standardize(features))
            distribution = self._joint(latent)
            if mode == 'latent-marginals':
                # Independent marginal draws within each step, as in the race predictor.
                mean, stddev = distribution.mean, distribution.stddev
                if repeats > 1:
                    mean, stddev = mean.expand(repeats, -1), stddev.expand(repeats, -1)
                sample = torch.distributions.Normal(mean, stddev).sample()
            elif mode == 'observation-joint':
                sample = self._joint(self._observation(latent)).sample()
            elif mode == 'observation-mean':
                observed = self._joint(self._observation(latent))
                sample = torch.distributions.Normal(observed.mean, distribution.stddev).sample()
            else:
                sample = distribution.rsample()
        return self.outputToReal(sample), distribution

    def sample_gp(self, ego_state, target_state):
        sample, _ = self._sample_features(self.state_to_tensor(ego_state, target_state)[None], 'observation-mean')
        return sample

    def sample_gp_par_vec(self, ego_state, target_states):
        features = self.state_to_tensor_vec(ego_state, target_states)
        sample, _ = self._sample_features(features, 'latent-marginals')
        return sample, None

    def sample_gp_par_multi_vec(self, ego_states, target_states, n_hyp):
        target = self._state_tensor(target_states).reshape(-1, n_hyp, 8)
        features = self._features(self._state_tensor(ego_states), target).reshape(-1, self.input_size)
        sample, _ = self._sample_features(features, 'observation-joint')
        return sample, None

    def sample_gp_par(self, ego_states, target_states):
        sample, distribution = self._sample_features(self._states_to_features(ego_states, target_states), 'latent-joint')
        return sample, distribution.covariance_matrix.detach().cpu().numpy()

    @torch.no_grad()
    def _sample_rollout(self, ego_state, target_state, plans, track, samples, *, joint=False, curvature=None):
        if samples < 1 or not plans:
            raise ValueError('Provide at least one sample and one ego plan.')
        if curvature is None:
            curvature = TrackCurvature.from_track(track, self.device)
        ego = torch.stack([self._ego_trajectory(ego_state, plan, curvature) for plan in plans], dim=1)
        horizon, hypotheses = ego.shape[:2]
        target = self._state_tensor(target_row(target_state)).expand(samples, hypotheses, 8).clone()
        trajectories = target.new_empty((samples, hypotheses, horizon, 5))
        trajectories[:, :, 0] = target[..., :5]
        offsets = torch.arange(3, dtype=target.dtype, device=self.device) * target_state.lookahead.dl
        mode = 'observation-joint' if joint else 'latent-marginals'
        for k in range(horizon - 1):
            if k == 0 and not joint and hypotheses == 1:
                # Every sample starts at the same state. Share the first marginal
                # GP evaluation while retaining all independent draws.
                features = self._features(ego[k], target[0])
                delta, _ = self._sample_features(features, mode, repeats=samples)
            else:
                features = self._features(ego[k], target).reshape(-1, self.input_size)
                delta, _ = self._sample_features(features, mode)
            target[..., :5].add_(delta.reshape(samples, hypotheses, 5))
            target[..., 5:] = curvature.lookahead(target[..., 0], offsets)
            trajectories[:, :, k + 1] = target[..., :5]
        return trajectories

    def sample_traj_gp_par(self, ego_state, target_state, ego_prediction, track, M):
        samples = self._sample_rollout(ego_state, target_state, [ego_prediction], track, M)
        return [_prediction(trajectory) for trajectory in samples[:, 0].cpu()]

    def sample_multi_traj_gp_par(self, ego_state, target_state, ego_prediction, track, M):
        samples = self._sample_rollout(ego_state, target_state, ego_prediction, track, M, joint=True)
        return [_prediction(trajectory) for trajectory in samples.flatten(0, 1).cpu()]

    @staticmethod
    def _sample_statistics(samples):
        if samples.shape[-3] < 2:
            raise ValueError('At least two trajectories are required for sample standard deviation.')
        mean = samples.mean(dim=-3)
        centered = samples[..., :2] - mean[..., :2].unsqueeze(-3)
        spread = (centered.square().sum(dim=-3) / (samples.shape[-3] - 1)).sqrt()
        return mean, spread

    def mean_and_cov_from_list(self, l_pred, M):
        if len(l_pred) != M:
            raise ValueError('M must equal the number of sample trajectories.')
        series = self._state_tensor([[pred.s, pred.x_tran, pred.e_psi, pred.v_long] for pred in l_pred])
        mean, spread = self._sample_statistics(series.transpose(-2, -1))
        return _prediction(mean, spread, l_pred[0].t)

    def _true_prediction_tensors(self, ego_state, target_state, ego_prediction, track, M, *, curvature=None):
        self.set_evaluation_mode()
        samples = self._sample_rollout(ego_state, target_state, [ego_prediction], track, M, curvature=curvature)
        return self._sample_statistics(samples[:, 0])

    def get_true_prediction_par(self, ego_state, target_state, ego_prediction, track, M=3):
        mean, spread = self._true_prediction_tensors(ego_state, target_state, ego_prediction, track, M)
        return _prediction(mean, spread, ego_state.t)

    def get_multi_prediction_par(self, ego_state, target_state, ego_predictions, track, M=3):
        self.set_evaluation_mode()
        samples = self._sample_rollout(ego_state, target_state, ego_predictions, track, M, joint=True)
        # The reference uses preds[j + i] for sample j and hypothesis i.
        indices = torch.arange(len(ego_predictions), device=self.device)[:, None] + torch.arange(M, device=self.device)
        means, spreads = self._sample_statistics(samples.flatten(0, 1)[indices])
        return [_prediction(mean, spread, ego_state.t) for mean, spread in zip(means.cpu(), spreads.cpu())]

    def _mean_rollout(self, ego_state, target_state, ego_prediction, track, *, analytic=False):
        curve = TrackCurvature.from_track(track, self.device)
        ego = self._ego_trajectory(ego_state, ego_prediction, curve)
        state = self._state_tensor(target_row(target_state))
        offsets = torch.arange(3, device=self.device, dtype=state.dtype) * target_state.lookahead.dl
        trajectory = state.new_empty((len(ego), 5))
        spread = state.new_zeros((len(ego), 2))
        trajectory[0] = state[:5]
        input_var = state.new_zeros(5)
        for i in range(len(ego) - 1):
            features = self._features(ego[i], state).unsqueeze(0)
            if analytic:
                mean, var = self.get_predicted_dist(features, input_var)
                mean = self.outputToReal(mean).flatten()
                input_var = var.flatten()
                diagonal = input_var[:2] * self.stds_y[0, 0].square()
            else:
                mean, covariance = self._predict_tensors(features)
                mean = mean[0]
                diagonal = covariance.diagonal()[:2]
            state[:4].add_(mean[:4])
            state[5:] = curve.lookahead(state[0], offsets)
            trajectory[i + 1] = state[:5]
            spread[i + 1] = diagonal
        return _prediction(trajectory, spread[1:] if analytic else spread, packed=False)

    def get_full_prediction(self, ego_state, target_state, ego_prediction, track):
        self.set_evaluation_mode()
        return self._mean_rollout(ego_state, target_state, ego_prediction, track)

    def get_predicted_dist(self, mu_x, sigma_x):
        """Derivative-based approximation for a GP with uncertain input."""
        features = self.standardize(mu_x).flatten()

        def terms(x):
            posterior = self._joint(self._observation(self._latent(x[None])))
            return torch.stack((posterior.mean.flatten(), posterior.covariance_matrix.diagonal()), dim=1)

        def variance_gradient(x):
            return torch.autograd.functional.jacobian(terms, x, create_graph=True)[:, 1]

        with torch.enable_grad(), gpytorch.settings.fast_pred_var():
            values = terms(features)
            derivatives = torch.autograd.functional.jacobian(terms, features)
            variance_hessian = torch.autograd.functional.jacobian(variance_gradient, features)
        sigma = self._state_tensor(sigma_x).reshape(-1)
        trace = variance_hessian.diagonal(dim1=-1, dim2=-2).sum(-1)
        variance = values[:, 1] + sigma * (0.5 * trace + derivatives[:, 0].square().sum(-1))
        return values[:, 0].detach(), variance.detach().unsqueeze(-1)

    def analytic_traj_pred(self, ego_state, target_state, ego_prediction, track):
        return self._mean_rollout(ego_state, target_state, ego_prediction, track, analytic=True)

    def get_analytic_pred(self, ego_state, target_state, ego_prediction, track):
        self.set_evaluation_mode()
        return self.analytic_traj_pred(ego_state, target_state, ego_prediction, track)

    def _observation_moments(self, features):
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            posterior = self._joint(self._observation(self._latent(self.standardize(features))))
            return self.outputToReal(posterior.mean), posterior

    def predict_gp_par(self, ego_states, target_states):
        means, posterior = self._observation_moments(self._states_to_features(ego_states, target_states))
        means = means.detach().cpu().numpy()
        return ([means] if len(ego_states) == 1 else list(means), posterior.covariance_matrix.detach().cpu().numpy())

    @torch.no_grad()
    def UKF_traj_gp_par(self, ego_state, target_state, ego_prediction, track):
        """Reproduce the reference's experimental sigma-point recurrence."""
        curve = TrackCurvature.from_track(track, self.device)
        initial_target = self._state_tensor(target_row(target_state))
        ego = self._ego_trajectory(ego_state, ego_prediction, curve)
        if len(ego) < 2:
            raise ValueError('The UKF path requires at least two ego states.')
        dims, alpha, beta = 5, 1.2, 1.2
        count = 2 * dims + 1
        lam = alpha**2 * dims - dims
        denom = dims + lam
        mean_weights = initial_target.new_full((count,), 1 / (2 * denom))
        mean_weights[0] = lam / denom
        cov_weights = mean_weights.clone()
        cov_weights[0] += 1 - alpha**2 + beta

        def points(center, covariance):
            columns = math.sqrt(denom) * torch.linalg.cholesky(covariance).T
            return torch.cat((center[None], center + columns, center - columns))

        mean_delta, posterior = self._observation_moments(self._features(ego[0], initial_target)[None])
        covariance = torch.diag(posterior.covariance_matrix.diagonal() * self.stds_y[0].square()).to(torch.float64)
        mean = initial_target[:5] + mean_delta[0]
        states = points(mean, covariance)
        trajectory = initial_target.new_empty((len(ego) + 1, 5))
        spread = initial_target.new_zeros((len(ego) + 1, 2))
        trajectory[0] = initial_target[:5]
        trajectory[0, 2] = target_state.e.psi
        trajectory[1], spread[1] = mean, covariance.diagonal()[:2]
        trajectory[1, 2] = target_state.e.psi + mean_delta[0, 2]

        offsets = torch.arange(3, device=self.device, dtype=states.dtype) * target_state.lookahead.dl
        for i in range(len(ego) - 1):
            target = torch.cat((states, curve.lookahead(states[:, 0], offsets)), dim=-1)
            target[0, 5:] = initial_target[5:]
            # In the reference only the positive points advance their ego input.
            lookahead = ego[0].expand(count, -1).clone()
            lookahead[1:dims + 1] = ego[max(i, 1)]
            delta, _ = self._observation_moments(self._features(lookahead, target))
            advanced = states + delta
            mean = mean_weights @ advanced
            centered = advanced - mean
            covariance = (centered.T * cov_weights) @ centered
            trajectory[i + 2], spread[i + 2] = mean, covariance.diagonal()[:2]
            states = points(mean, covariance)
        return _prediction(trajectory, spread, packed=False)

    def get_UKF_prediction_par(self, ego_state, target_state, ego_prediction, track):
        self.set_evaluation_mode()
        return self.UKF_traj_gp_par(ego_state, target_state, ego_prediction, track)

    def save_model(self, path):
        from .checkpoint import save_checkpoint

        return save_checkpoint(self, path)
