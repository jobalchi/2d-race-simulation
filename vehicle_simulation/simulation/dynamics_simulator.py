from vehicle_simulation.common.pytypes import VehicleState
from vehicle_simulation.dynamics.models.dynamics_models import get_dynamics_model
from vehicle_simulation.dynamics.models.model_types import DynamicsConfig


RK4_BACKENDS = ('casadi', 'jax', 'jax-gpu')


class DynamicsSimulator:
    """Advance vehicle states using the configured dynamics model."""

    def __init__(self, t0: float, dynamics_config: DynamicsConfig, track=None, *, rk4_backend='casadi'):
        if rk4_backend not in RK4_BACKENDS:
            raise ValueError(f'Unknown numerical RK4 backend: {rk4_backend}')
        self.model = get_dynamics_model(t0, dynamics_config, track=track)
        if rk4_backend != 'casadi':
            self.model.enable_jax_rk4(platform='gpu' if rk4_backend == 'jax-gpu' else 'cpu')

    def step(self, state: VehicleState) -> None:
        self.model.step(state)
