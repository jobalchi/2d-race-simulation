"""Sample and propagate the MLP's one-step Gaussian predictions."""

from array import array

import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction

from ..base import BasePredictor


class MLPPredictor(BasePredictor):
    def __init__(self, N, track, *, checkpoint, use_GPU=False, M=50, interval=0.1):
        super().__init__(N=N, track=track, interval=interval)
        import torch

        from ..features import TrackCurvature
        from .checkpoint import load_checkpoint

        if N < 1 or M < 2:
            raise ValueError('MLP prediction requires a positive horizon and at least two samples.')
        if use_GPU and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested for MLP prediction, but PyTorch cannot access it.')
        self.device = torch.device('cuda' if use_GPU else 'cpu')
        self.model = load_checkpoint(checkpoint, self.device)
        self.curvature = TrackCurvature.from_track(track, self.device)
        self.M = M

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        import torch

        from ..features import ego_trajectory, state_features, target_row, vehicle_row

        if ego_state is None or ego_prediction is None or ego_prediction.s is None:
            raise ValueError('MLP prediction requires the current ego state and a planned ego trajectory.')
        if len(ego_prediction.s) != self.N:
            raise ValueError(f'The MLP predictor expects {self.N} ego trajectory points.')

        with torch.no_grad():
            ego = torch.as_tensor(vehicle_row(ego_state), dtype=torch.float64, device=self.device)
            ego = ego_trajectory(ego, ego_prediction, self.device, horizon=self.N)
            target = torch.as_tensor(target_row(target_state), dtype=torch.float64, device=self.device)
            target = target.expand(self.M, -1).clone()
            offsets = torch.arange(3, dtype=target.dtype, device=self.device) * target_state.lookahead.dl
            samples = target.new_empty((self.M, self.N, 5))
            samples[:, 0] = target[:, :5]
            for k in range(self.N - 1):
                mean, variance = self.model.distribution(state_features(ego[k], target))
                target[:, :5].add_(mean + variance.sqrt() * torch.randn_like(mean))
                target[:, 5:] = self.curvature.lookahead(target[:, 0], offsets)
                samples[:, k + 1] = target[:, :5]

        return self._trajectory_prediction(samples.cpu().numpy(), ego_state.t)

    def _trajectory_prediction(self, samples, time):
        if not np.isfinite(samples).all():
            raise RuntimeError('The MLP produced a non-finite trajectory.')
        mean = samples.mean(axis=0)
        mean[:, 2] = np.arctan2(np.sin(samples[:, :, 2]).mean(axis=0), np.cos(samples[:, :, 2]).mean(axis=0))
        mean[0] = samples[0, 0]
        poses = self.track.local_to_global_batch(samples[..., :3])
        xy = poses[..., :2].mean(axis=0)
        yaw = np.arctan2(np.sin(poses[..., 2]).mean(axis=0), np.cos(poses[..., 2]).mean(axis=0))
        xy[0], yaw[0] = poses[0, 0, :2], poses[0, 0, 2]

        # The controller and replay expect position covariance in the predicted vehicle's heading frame.
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        rotation = np.stack((cos_yaw, -sin_yaw, sin_yaw, cos_yaw), axis=-1).reshape(-1, 2, 2)
        centered_xy = np.einsum('mhi,hij->mhj', poses[..., :2] - xy, rotation)
        centered_sey = samples[..., :2] - mean[None, :, :2]
        xy_cov = np.einsum('mhi,mhj->hij', centered_xy, centered_xy) / (self.M - 1)
        sey_cov = np.einsum('mhi,mhj->hij', centered_sey, centered_sey) / (self.M - 1)
        xy_cov[0] = sey_cov[0] = 0

        return VehiclePrediction(t=time, x=array('d', xy[:, 0]), y=array('d', xy[:, 1]), psi=array('d', yaw),
                                 s=array('d', mean[:, 0]), x_tran=array('d', mean[:, 1]), e_psi=array('d', mean[:, 2]),
                                 v_long=array('d', mean[:, 3]), psidot=array('d', mean[:, 4]),
                                 xy_cov=xy_cov, sey_cov=array('d', sey_cov.ravel()))
