"""Convert sampled Frenet trajectories into a mean and position covariance."""

from array import array

import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction


def trajectory_prediction(track, samples, time, *, model_name):
    if not np.isfinite(samples).all():
        raise RuntimeError(f'The {model_name} produced a non-finite trajectory.')
    mean = samples.mean(axis=0)
    mean[:, 2] = np.arctan2(np.sin(samples[:, :, 2]).mean(axis=0), np.cos(samples[:, :, 2]).mean(axis=0))
    mean[0] = samples[0, 0]
    poses = track.local_to_global_batch(samples[..., :3])
    xy = poses[..., :2].mean(axis=0)
    yaw = np.arctan2(np.sin(poses[..., 2]).mean(axis=0), np.cos(poses[..., 2]).mean(axis=0))
    xy[0], yaw[0] = poses[0, 0, :2], poses[0, 0, 2]

    # The controller and replay expect position covariance in the predicted vehicle's heading frame.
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
