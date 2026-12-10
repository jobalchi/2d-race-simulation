"""Default vehicle dynamics settings for head-to-head simulations."""

from vehicle_simulation.dynamics.models.model_types import DynamicBicycleConfig


dt = 0.1

ego_dynamics_config = DynamicBicycleConfig(
    dt=dt,
    model_name="dynamic_bicycle_full",
    wheel_dist_front=0.13,
    wheel_dist_rear=0.13,
    slip_coefficient=0.9,
)

tar_dynamics_config = ego_dynamics_config.copy()
