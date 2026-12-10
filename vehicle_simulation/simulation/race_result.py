"""Recorded race trajectories and finishing times."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction


CAR_NAMES = ('Ego', 'Target')


@dataclass
class RaceResult:
    times: np.ndarray
    poses: np.ndarray  # time × car × [x, y, heading, track distance, speed]
    finish_times: tuple[float | None, float | None]
    solver_fallbacks: tuple[int, int]
    laps: int
    track_length: float
    predictions: tuple[tuple[VehiclePrediction | None, VehiclePrediction | None], ...] = ()  # time × predicted car

    def summary(self):
        finished = [i for i, finish in enumerate(self.finish_times) if finish is not None]
        if finished:
            winner = min(finished, key=self.finish_times.__getitem__)
            return f'{CAR_NAMES[winner]} wins in {self.finish_times[winner]:.2f} s'
        lead = int(np.argmax(self.poses[-1, :, 3]))
        return f'Time limit reached · {CAR_NAMES[lead]} leads'
