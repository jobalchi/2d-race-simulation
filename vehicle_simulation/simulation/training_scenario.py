"""Randomized curve and chicane scenarios for opponent-model training."""

from dataclasses import dataclass

import numpy as np

from vehicle_simulation.common.pytypes import BodyLinearVelocity, ParametricPose, VehicleState
from vehicle_simulation.common.tracks.radius_arclength_track import RadiusArclengthTrack
from vehicle_simulation.common.tracks.track_lib import ChicaneTrack, CurveTrack
from vehicle_simulation.controllers.default_configs import width


@dataclass
class ScenarioDefinition:
    track_type: str
    track: RadiusArclengthTrack
    ego_init_state: VehicleState
    tar_init_state: VehicleState
    ego_obs_avoid_d: float = 0.1
    tar_obs_avoid_d: float = 0.1

    def __post_init__(self):
        self.length = self.track.track_length
        if self.track.phase_out:
            self.length -= self.track.cl_segs[-1, 0]


class TrainingScenarioGenerator:
    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)
        speed_factor = 1.3
        self.ego_min = [0.2, -0.3 * width, -0.02, 0.5 * speed_factor]
        self.ego_max = [0.4, 0.3 * width, 0.02, 1.0 * speed_factor]
        self.target_min = [0.9, -0.3 * width, -0.02, 0.5 * speed_factor]
        self.target_max = [1.2, 0.3 * width, 0.02, 1.0 * speed_factor]

    def _curve(self):
        angle = self.rng.uniform(np.pi / 5, np.pi / 1.2)
        angle = self.rng.choice([-1, 1]) * angle
        minimum = 0.5 * width * abs(angle) * 1.05
        length = self.rng.uniform(minimum, minimum * 2)
        return CurveTrack(enter_straight_length=4, curve_length=length, curve_swept_angle=angle,
                          exit_straight_length=5, width=width, slack=0.8, phase_out=True, ccw=False)

    def _chicane(self):
        direction = self.rng.choice([-1, 1])
        angle1 = direction * self.rng.uniform(np.pi / 7, np.pi / 3)
        minimum1 = 0.5 * width * np.pi * abs(angle1) / np.pi
        length1 = self.rng.uniform(minimum1, minimum1 * 4)
        angle2 = direction * self.rng.uniform(np.pi / 7, np.pi / 3)
        minimum2 = 0.5 * width * np.pi * abs(angle2) / np.pi
        length2 = self.rng.uniform(minimum2, minimum2 * 4)
        return ChicaneTrack(enter_straight_length=4, curve1_length=length1, curve1_swept_angle=angle1,
                            mid_straight_length=0.5, curve2_length=length2, curve2_swept_angle=angle2,
                            exit_straight_length=5, width=width, slack=0.8, phase_out=True, mirror=False)

    @staticmethod
    def _vehicle(track, values):
        s, lateral, heading, speed = values
        state = VehicleState(t=0., p=ParametricPose(s=s, x_tran=lateral, e_psi=heading),
                             v=BodyLinearVelocity(v_long=speed))
        track.update_curvature(state)
        return state

    def generate(self):
        track_type = self.rng.choice(('curve', 'chicane'))
        ego = self.rng.uniform(self.ego_min, self.ego_max)
        target = self.rng.uniform(self.target_min, self.target_max)
        while abs(target[0] - ego[0]) < 0.5 and abs(target[1] - ego[1]) < 0.4:
            ego = self.rng.uniform(self.ego_min, self.ego_max)
            target = self.rng.uniform(self.target_min, self.target_max)

        track = self._curve() if track_type == 'curve' else self._chicane()
        return ScenarioDefinition(str(track_type), track, self._vehicle(track, ego), self._vehicle(track, target))
