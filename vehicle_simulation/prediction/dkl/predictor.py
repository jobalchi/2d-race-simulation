"""Condition sampled GP rollouts on recent vehicle interactions and the ego plan."""

from collections import deque
import math

from ..base import BasePredictor
from ..trajectory_samples import trajectory_prediction


class DKLPredictor(BasePredictor):
    model_type = 'dkl'

    def __init__(self, N, track, *, checkpoint, use_GPU=None, M=25, interval=0.1):
        super().__init__(N=N, track=track, interval=interval)
        import torch

        from ..features import TrackCurvature
        from .checkpoint import load_checkpoint
        from .models import HISTORY_STEPS

        if N < 1 or M < 2 or interval <= 0:
            raise ValueError('Use a positive horizon and interval and at least two trajectory samples.')
        if use_GPU is None:
            use_GPU = torch.cuda.is_available()
        elif use_GPU and not torch.cuda.is_available():
            raise RuntimeError(f'CUDA was requested for {self.model_type.upper()}, but PyTorch cannot access it.')
        self.device = torch.device('cuda' if use_GPU else 'cpu')
        self.model = load_checkpoint(checkpoint, kind=self.model_type, device=self.device)
        self.curvature = TrackCurvature.from_track(track, self.device)
        self.history = deque(maxlen=HISTORY_STEPS)
        self.last_time = None
        self.M = M

    def observe(self, ego_state, target_state):
        import torch

        from ..features import state_features, vehicle_track_row

        ego = torch.as_tensor(vehicle_track_row(ego_state), dtype=torch.float64, device=self.device)
        target = torch.as_tensor(vehicle_track_row(target_state), dtype=torch.float64, device=self.device)
        feature = state_features(ego, target).to(self.model.means_x)
        time = ego_state.t
        if self.last_time is not None:
            elapsed = time - self.last_time
            tolerance = self.dt * 1e-3
            if abs(elapsed) <= tolerance:
                self.history.pop()
            elif not math.isclose(elapsed, self.dt, rel_tol=0., abs_tol=tolerance):
                self.history.clear()
        self.history.append(feature)
        self.last_time = time

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        if ego_state is None:
            raise ValueError(f'{self.model_type.upper()} needs the current ego and target states.')
        self.observe(ego_state, target_state)
        if len(self.history) < self.history.maxlen or ego_prediction is None or ego_prediction.s is None:
            return None
        if len(ego_prediction.s) != self.N:
            raise ValueError(f'{self.model_type.upper()} expects {self.N} ego trajectory points.')
        return self._rollout(ego_state, target_state, ego_prediction)

    def _posterior(self, history):
        return self.model(history)

    def _rollout(self, ego_state, target_state, ego_prediction):
        import gpytorch
        import torch

        from ..features import ego_trajectory, state_features, vehicle_row, vehicle_track_row
        from .models import OUTPUT_SIZE

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            initial_ego = torch.as_tensor(vehicle_row(ego_state), dtype=torch.float64, device=self.device)
            ego = ego_trajectory(initial_ego, ego_prediction, self.device, horizon=self.N,
                                 curvature=self.curvature, lookahead_step=ego_state.lookahead.dl)
            target = torch.as_tensor(vehicle_track_row(target_state), dtype=torch.float64, device=self.device)
            target = target.expand(self.M, -1).clone()
            offsets = torch.arange(3, dtype=target.dtype, device=self.device) * target_state.lookahead.dl
            samples = target.new_empty((self.M, self.N, OUTPUT_SIZE))
            samples[:, 0] = target[:, :OUTPUT_SIZE]
            history = torch.stack(tuple(self.history), dim=-1).unsqueeze(0)

            for k in range(self.N - 1):
                posterior = self._posterior(history)
                noise = torch.randn_like(posterior.mean.expand(self.M, -1))
                changes = (posterior.mean + posterior.stddev * noise) * self.model.stds_y + self.model.means_y
                target[:, :OUTPUT_SIZE].add_(changes)
                samples[:, k + 1] = target[:, :OUTPUT_SIZE]
                if k + 2 < self.N:
                    target[:, OUTPUT_SIZE:] = self.curvature.lookahead(target[:, 0], offsets)
                    next_feature = state_features(ego[k + 1], target).to(history).unsqueeze(-1)
                    history = torch.cat((history[..., 1:].expand(self.M, -1, -1), next_feature), dim=-1)

        return trajectory_prediction(self.track, samples.cpu().numpy(), ego_state.t,
                                     model_name=self.model_type.upper())
