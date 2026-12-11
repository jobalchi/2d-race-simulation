"""Sample and propagate the MLP's one-step Gaussian predictions."""

from ..base import BasePredictor
from ..trajectory_samples import trajectory_prediction


class MLPPredictor(BasePredictor):
    def __init__(self, N, track, *, checkpoint, use_GPU=None, M=50, interval=0.1):
        super().__init__(N=N, track=track, interval=interval)
        import torch

        from ..features import TrackCurvature
        from .checkpoint import load_checkpoint

        if N < 1 or M < 2:
            raise ValueError('MLP prediction requires a positive horizon and at least two samples.')
        if use_GPU is None:
            use_GPU = torch.cuda.is_available()
        elif use_GPU and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested for MLP prediction, but PyTorch cannot access it.')
        self.device = torch.device('cuda' if use_GPU else 'cpu')
        self.model = load_checkpoint(checkpoint, self.device)
        self.curvature = TrackCurvature.from_track(track, self.device)
        self.M = M

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        import torch

        from ..features import INPUT_SIZE, ego_trajectory, state_features, target_row, vehicle_row

        if ego_state is None or ego_prediction is None or ego_prediction.s is None:
            raise ValueError('MLP prediction requires the current ego state and a planned ego trajectory.')
        if len(ego_prediction.s) != self.N:
            raise ValueError(f'The MLP predictor expects {self.N} ego trajectory points.')

        with torch.no_grad():
            ego = torch.as_tensor(vehicle_row(ego_state), dtype=torch.float64, device=self.device)
            ego = ego_trajectory(ego, ego_prediction, self.device, horizon=self.N,
                                 curvature=self.curvature if self.model.input_size == INPUT_SIZE else None,
                                 lookahead_step=ego_state.lookahead.dl)
            target = torch.as_tensor(target_row(target_state), dtype=torch.float64, device=self.device)
            target = target.expand(self.M, -1).clone()
            offsets = torch.arange(3, dtype=target.dtype, device=self.device) * target_state.lookahead.dl
            samples = target.new_empty((self.M, self.N, 5))
            samples[:, 0] = target[:, :5]
            for k in range(self.N - 1):
                features = state_features(ego[k], target, input_size=self.model.input_size)
                mean, variance = self.model.distribution(features)
                target[:, :5].add_(mean + variance.sqrt() * torch.randn_like(mean))
                target[:, 5:] = self.curvature.lookahead(target[:, 0], offsets)
                samples[:, k + 1] = target[:, :5]

        return self._trajectory_prediction(samples.cpu().numpy(), ego_state.t)

    def _trajectory_prediction(self, samples, time):
        return trajectory_prediction(self.track, samples, time, model_name='MLP', legacy_uncertainty=False)
