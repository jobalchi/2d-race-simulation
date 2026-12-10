"""Shared feature exports and the original GP uncertainty transform."""

import torch

from ..features import TrackCurvature, ego_trajectory, state_features, target_row, vehicle_row

__all__ = ['TrackCurvature', 'ego_trajectory', 'state_features', 'target_row', 'vehicle_row',
           'heading_aligned_uncertainty']


def heading_aligned_uncertainty(track, positions, lateral, heading, spread, factor):
    """Apply the original two diagonal uncertainty formulas across the horizon."""
    c = track.at(positions)
    radius = torch.reciprocal(torch.where(c == 0, 1., c))
    scale = torch.where(c == 0, 1., (radius - lateral) / radius)
    longitudinal = spread[..., 0] * scale
    transverse = spread[..., 1]
    cos2, sin2 = heading.cos().square(), heading.sin().square()
    diagonal = torch.stack((cos2 * longitudinal + sin2 * transverse,
                            sin2 * longitudinal + cos2 * transverse), dim=-1)
    xy = torch.diag_embed(diagonal.abs() * factor)
    xy[0].zero_()
    return xy
