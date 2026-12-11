"""Feature construction and piecewise track curvature in tensor form."""

from dataclasses import dataclass

import torch


LEGACY_INPUT_SIZE = 11
INPUT_SIZE = 16


def vehicle_row(state):
    return state.p.s, state.p.x_tran, state.p.e_psi, state.v.v_long, state.w.w_psi


def vehicle_track_row(state):
    return (*vehicle_row(state), *state.lookahead.curvature[:3])


target_row = vehicle_track_row


def state_features(ego, target, *, input_size=INPUT_SIZE):
    offset_y = ego[..., 1] - target[..., 1]
    offset_s = target[..., 0] - ego[..., 0]
    ego_terms = ego[..., 2:4].expand((*offset_y.shape, 2))
    target_terms = target[..., 1:].expand((*offset_s.shape, 7))
    # Keep the first 11 columns in the order used by earlier checkpoints.
    terms = (offset_y.unsqueeze(-1), ego_terms, offset_s.unsqueeze(-1), target_terms)
    if input_size == INPUT_SIZE:
        ego_lateral = ego[..., 1:2].expand((*offset_y.shape, 1))
        ego_yaw_curvature = ego[..., 4:8].expand((*offset_y.shape, 4))
        terms += (ego_lateral, ego_yaw_curvature)
    return torch.cat(terms, dim=-1)


def ego_trajectory(initial, plan, device, *, horizon=None, curvature=None, lookahead_step=None):
    if horizon is None:
        horizon = len(plan.x) if plan.x is not None else len(plan.s)
    if horizon < 1:
        raise ValueError('The ego plan must contain at least one state.')
    state_size = 4 if curvature is None else 5
    states = initial[:state_size][None]
    if horizon > 1:
        fields = (plan.s, plan.x_tran, plan.e_psi, plan.v_long)
        if curvature is not None:
            fields += (plan.psidot,)
        if any(series is None or len(series) < horizon for series in fields):
            raise ValueError('The ego plan must provide a Frenet state for each prediction step, '
                             'including yaw rate for the expanded features.')
        tail = torch.stack([torch.as_tensor(series[1:horizon], dtype=torch.float64, device=device)
                            for series in fields], dim=-1)
        states = torch.cat((states, tail), dim=0)
    if curvature is None:
        return states
    offsets = torch.arange(3, dtype=states.dtype, device=device) * lookahead_step
    return torch.cat((states, curvature.lookahead(states[:, 0], offsets)), dim=-1)


@dataclass
class TrackCurvature:
    length: torch.Tensor
    breaks: torch.Tensor
    values: torch.Tensor

    @classmethod
    def from_track(cls, track, device):
        points = torch.as_tensor(track.key_pts, device=device, dtype=torch.float64)
        length = torch.as_tensor(track.track_length, device=device, dtype=torch.float64)
        return cls(length, points[1:-1, 3].contiguous(), points[1:, 5].contiguous())

    def at(self, s):
        wrapped = torch.remainder(s, self.length)
        return self.values[torch.searchsorted(self.breaks, wrapped.contiguous(), right=True)]

    def lookahead(self, s, offsets):
        return self.at(s.unsqueeze(-1) + offsets)


def heading_aligned_uncertainty(track, positions, lateral, heading, spread, factor):
    """Apply the legacy GP uncertainty transform to Frenet sample standard deviations."""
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
