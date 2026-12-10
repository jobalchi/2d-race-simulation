"""Predict an opponent by replaying its previous input plan."""

import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction

from ..base import BasePredictor


class RolloutPredictor(BasePredictor):
    """Propagate the measured target state using its simulator and last input plan."""

    def __init__(self, simulator, N=10):
        super().__init__(N=N, track=simulator.model.track, interval=simulator.model.dt)
        self.simulator = simulator
        self._input_plan = None

    def set_input_plan(self, plan):
        """Store the target's previous acceleration and steering sequence, or clear it with None."""
        self._input_plan = np.array(plan, copy=True) if plan is not None and len(plan) else None

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        model = self.simulator.model
        state = target_state.copy()
        samples = np.empty((self.N, model.n_q))
        commands = self._input_plan
        if commands is None:
            commands = model.input2u(state.u)[None, :]

        for index in range(self.N):
            samples[index] = model.state2q(state)
            if index + 1 < self.N:
                # The first planned command was already applied. Hold the last command at the end of the plan.
                command = commands[min(index + 1, len(commands) - 1)]
                model.u2input(state.u, command)
                self.simulator.step(state)

        prediction = VehiclePrediction(t=target_state.t)
        model.qu2prediction(prediction, samples)
        return prediction
