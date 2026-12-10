"""Map predicted positions and their uncertainty contours to the replay axes."""

from itertools import repeat

import numpy as np


_ANGLES = np.linspace(0, 2 * np.pi, 33)
_UNIT_CIRCLE = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_EMPTY_POSITIONS = np.empty((0, 2))


def _global_poses(track, local):
    poses = np.full((len(local), 3), np.nan)
    for i in np.flatnonzero(np.isfinite(local).all(axis=1)):
        poses[i] = track.local_to_global(local[i])
    return poses


def _ellipse_offsets(covariances, limit):
    matrices = np.asarray(covariances, dtype=float)
    if matrices.size % 4:
        return np.empty(0, dtype=int), np.empty((0, len(_UNIT_CIRCLE), 2))
    matrices = matrices.reshape(-1, 2, 2)[:limit]
    indices = np.flatnonzero(np.isfinite(matrices).all(axis=(1, 2)))
    matrices = matrices[indices]
    variances, axes = np.linalg.eigh((matrices + matrices.swapaxes(1, 2)) * 0.5)
    usable = (variances >= -1e-12).all(axis=1) & (variances > 0).any(axis=1)
    radii = 2 * np.sqrt(np.maximum(variances[usable], 0))
    offsets = (_UNIT_CIRCLE * radii[:, None, :]) @ axes[usable].swapaxes(1, 2)
    return indices[usable], offsets


def prediction_geometry(track, prediction):
    """Return world positions and two-standard-deviation ellipse outlines."""
    if prediction is None:
        return _EMPTY_POSITIONS, []

    local = np.empty((0, 3))
    if prediction.s is not None and prediction.x_tran is not None:
        headings = prediction.e_psi if prediction.e_psi is not None else repeat(0.)
        local = np.asarray(list(zip(prediction.s, prediction.x_tran, headings)), dtype=float).reshape(-1, 3)

    if prediction.x is not None and len(prediction.x) and prediction.y is not None and len(prediction.y):
        xy = np.asarray(list(zip(prediction.x, prediction.y)), dtype=float)
        headings = np.asarray(prediction.psi, dtype=float) if prediction.psi is not None else np.empty(0)
    else:
        poses = _global_poses(track, local)
        xy, headings = poses[:, :2], poses[:, 2]

    if prediction.xy_cov is not None:
        indices, offsets = _ellipse_offsets(prediction.xy_cov, min(len(xy), len(headings)))
        valid = np.isfinite(xy[indices]).all(axis=1) & np.isfinite(headings[indices])
        indices, offsets = indices[valid], offsets[valid]
        cos_psi, sin_psi = np.cos(headings[indices]), np.sin(headings[indices])
        rotation = np.column_stack((cos_psi, sin_psi, -sin_psi, cos_psi)).reshape(-1, 2, 2)
        return xy, offsets @ rotation + xy[indices, None, :]

    if prediction.sey_cov is not None:
        indices, offsets = _ellipse_offsets(prediction.sey_cov, len(local))
        points = (local[indices, None, :2] + offsets).reshape(-1, 2)
        outlines = _global_poses(track, np.column_stack((points, np.zeros(len(points)))))
        return xy, outlines[:, :2].reshape(-1, len(_UNIT_CIRCLE), 2)

    return xy, []
