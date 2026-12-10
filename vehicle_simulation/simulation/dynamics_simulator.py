from vehicle_simulation.common.pytypes import VehicleState
from vehicle_simulation.dynamics.models.dynamics_models import get_dynamics_model
from vehicle_simulation.dynamics.models.model_types import DynamicsConfig


class DynamicsSimulator:
    """Advance vehicle states using the configured dynamics model."""

    def __init__(self, t0: float, dynamics_config: DynamicsConfig, track=None):
        self.model = get_dynamics_model(t0, dynamics_config, track=track)

    def step(self, state: VehicleState) -> None:
        self.model.step(state)
