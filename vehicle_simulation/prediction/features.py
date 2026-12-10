"""Feature construction and piecewise track curvature in tensor form."""

from dataclasses import dataclass

import torch


def vehicle_row(state):
    return state.p.s, state.p.x_tran, state.p.e_psi, state.v.v_long, state.w.w_psi


def target_row(state):
    curvature = state.lookahead.curvature
    return (*vehicle_row(state), curvature[0], curvature[1], curvature[2])


def state_features(ego, target):
    offset_y = ego[..., 1] - target[..., 1]
    offset_s = target[..., 0] - ego[..., 0]
    ego_terms = ego[..., 2:4].expand((*offset_y.shape, 2))
    target_terms = target[..., 1:].expand((*offset_s.shape, 7))
    return torch.cat((offset_y.unsqueeze(-1), ego_terms, offset_s.unsqueeze(-1), target_terms), dim=-1)


def ego_trajectory(initial, plan, device, *, horizon=None):
    if horizon is None:
        horizon = len(plan.x) if plan.x is not None else len(plan.s)
    if horizon < 1:
        raise ValueError('The ego plan must contain at least one state.')
    tail = torch.stack([torch.as_tensor(series[1:horizon], dtype=torch.float64, device=device)
                        for series in (plan.s, plan.x_tran, plan.e_psi, plan.v_long)], dim=-1)
    if len(tail) != horizon - 1:
        raise ValueError('The ego plan must provide a Frenet state for each prediction step.')
    return torch.cat((initial[:4][None], tail), dim=0)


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
