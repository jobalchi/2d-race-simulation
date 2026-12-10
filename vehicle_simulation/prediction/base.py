"""Shared interface and per-vehicle bookkeeping for trajectory predictors."""

from abc import ABC, abstractmethod

import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction, VehicleState


class BasePredictor(ABC):
    def __init__(self, N=10, track=None, interval=0.1, startup_cycles=5,
                 clear_timeout=1, destroy_timeout=5, cov=0):
        self.N = N
        self.track = track
        self.dt = interval
        self.cov = cov
        self.startup_cycles_needed = startup_cycles
        self.clear_timeout = clear_timeout
        self.destroy_timeout = destroy_timeout
        self.startup_cycles_done = {}
        self.predictions = {}
        self.memory_dict = {}
        self.last_update = {}
        self.last_env_state = {}

    @abstractmethod
    def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
                       ego_prediction: VehiclePrediction, tar_prediction=None):
        """Return the predicted trajectory for the target vehicle."""

    def _position_covariance(self):
        diagonal = np.diag([self.cov, self.cov])
        return np.repeat(diagonal[None, :, :], self.N, axis=0)

    def update(self, env_state, t):
        """Refresh the predictions for the named measurements available at time t."""
        self.last_env_state = env_state.copy()
        self._update_env_state(env_state, t)
        self._check_stale_vehicles(env_state, t)
        return self.predictions

    def _update_env_state(self, env_state, t):
        for name, state in env_state.items():
            previous_update = self.last_update.get(name)
            self.last_update[name] = t
            if name not in self.predictions:
                self._add_predictor(name, state, t)
            elif previous_update is None or t - previous_update > self.clear_timeout:
                self._restart_predictor(name, state, t)
            else:
                self._update_predictor(name, state, t)

    def _add_predictor(self, name, state, t):
        self.predictions[name] = None
        self._restart_predictor(name, state, t)

    def _restart_predictor(self, name, state, t):
        self.startup_cycles_done[name] = 0
        self.memory_dict[name] = None
        self._update_predictor(name, state, t)

    def _update_predictor(self, name, state, t):
        self.predictions[name] = self.get_prediction(None, state, None)

    def _check_stale_vehicles(self, env_state, t):
        for name in self.predictions.keys() - env_state.keys():
            if t - self.last_update[name] > self.destroy_timeout:
                self._destroy_predictor(name)

    def _destroy_predictor(self, name):
        self.startup_cycles_done.pop(name)
        self.predictions.pop(name)
        self.memory_dict.pop(name)
        self.last_update.pop(name)

    def plot(self, fig, t, update_vehicles=False):
        """Send available predictions and optional measurements to a plotter."""
        for name, prediction in self.predictions.items():
            if prediction is None:
                continue
            fig.update_vehicle_prediction(name, pred_data=prediction)
            if update_vehicles and self.last_env_state.get(name) is not None:
                fig.update_vehicle_state(name, est_data=self.last_env_state[name])
