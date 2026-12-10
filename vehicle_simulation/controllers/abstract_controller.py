from abc import ABC, abstractmethod

from vehicle_simulation.common.pytypes import VehiclePrediction


class AbstractController(ABC):
    needs_env_state = False

    @abstractmethod
    def initialize(self):
        """Prepare the controller for use."""

    @abstractmethod
    def solve(self, *args, **kwargs):
        """Compute a control action."""

    @abstractmethod
    def step(self, estimated_state, env_state=None):
        """Write the control action into the estimated vehicle state."""

    def get_prediction(self):
        return VehiclePrediction()

    def get_ss(self):
        return VehiclePrediction()
