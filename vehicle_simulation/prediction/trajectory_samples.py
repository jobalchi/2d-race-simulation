"""Package sampled trajectories and their position uncertainty."""

from array import array
import math

import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction


DEFAULT_LEGACY_COV_FACTOR = math.sqrt(2.)


def _legacy_uncertainty(track, samples, mean_pose):
    import torch

    from .features import TrackCurvature, heading_aligned_uncertainty

    # Preserve the GP convention: the diagonals come from sample standard deviations.
    spread = samples[..., :2].std(axis=0, ddof=1)
    positions, lateral, heading = torch.as_tensor(mean_pose).T
    curvature = TrackCurvature.from_track(track, positions.device)
    xy_cov = heading_aligned_uncertainty(curvature, positions, lateral, heading, torch.as_tensor(spread),
                                         DEFAULT_LEGACY_COV_FACTOR).numpy()
    sey_cov = np.zeros_like(xy_cov)
    sey_cov[:, 0, 0], sey_cov[:, 1, 1] = spread.T
    return xy_cov, sey_cov


def trajectory_prediction(track, samples, time, *, model_name, legacy_uncertainty=True):
    if not np.isfinite(samples).all():
        raise RuntimeError(f'The {model_name} produced a non-finite trajectory.')
    mean = samples.mean(axis=0)
    legacy_pose = mean[:, :3].copy()
    mean[:, 2] = np.arctan2(np.sin(samples[:, :, 2]).mean(axis=0), np.cos(samples[:, :, 2]).mean(axis=0))
    mean[0] = samples[0, 0]
    poses = track.local_to_global_batch(samples[..., :3])
    xy = poses[..., :2].mean(axis=0)
    yaw = np.arctan2(np.sin(poses[..., 2]).mean(axis=0), np.cos(poses[..., 2]).mean(axis=0))
    xy[0], yaw[0] = poses[0, 0, :2], poses[0, 0, 2]

    if legacy_uncertainty:
        xy_cov, sey_cov = _legacy_uncertainty(track, samples, legacy_pose)
    else:
        # Compute sample covariance in the predicted vehicle's heading frame.
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        rotation = np.stack((cos_yaw, -sin_yaw, sin_yaw, cos_yaw), axis=-1).reshape(-1, 2, 2)
        centered_xy = np.einsum('mhi,hij->mhj', poses[..., :2] - xy, rotation)
        centered_sey = samples[..., :2] - mean[None, :, :2]
        xy_cov = np.einsum('mhi,mhj->hij', centered_xy, centered_xy) / (len(samples) - 1)
        sey_cov = np.einsum('mhi,mhj->hij', centered_sey, centered_sey) / (len(samples) - 1)

    xy_cov[0] = sey_cov[0] = 0
    return VehiclePrediction(t=time, x=array('d', xy[:, 0]), y=array('d', xy[:, 1]), psi=array('d', yaw),
                             s=array('d', mean[:, 0]), x_tran=array('d', mean[:, 1]), e_psi=array('d', mean[:, 2]),
                             v_long=array('d', mean[:, 3]), psidot=array('d', mean[:, 4]),
                             xy_cov=xy_cov, sey_cov=array('d', sey_cov.ravel()))
