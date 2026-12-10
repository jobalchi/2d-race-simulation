import numpy as np

from vehicle_simulation.common.pytypes import BodyLinearVelocity, ParametricPose, VehicleActuation, VehicleState
from vehicle_simulation.controllers.default_configs import nl_mpc_params
from vehicle_simulation.controllers.nl_mpc import NL_MPC
from vehicle_simulation.dynamics.models.model_types import DynamicBicycleConfig
from vehicle_simulation.simulation.dynamics_simulator import DynamicsSimulator

from ..base import BasePredictor


class NLMPCPredictor(BasePredictor):
    """Predict centerline tracking with the six-state Frenet bicycle model."""

    def __init__(self, N, track, cov=0, v_ref=1.9, *, interval=0.1):
        super().__init__(N=N, track=track, interval=interval, cov=cov)
        self.v_ref = v_ref
        self.nl_mpc_controller = None

    def set_warm_start(self):
        if self.track is None:
            raise ValueError('NLMPCPredictor requires a track before initialization.')

        config = DynamicBicycleConfig(dt=self.dt, model_name='dynamic_bicycle_cl',
                                      wheel_dist_front=0.13, wheel_dist_rear=0.13)
        simulator = DynamicsSimulator(0, dynamics_config=config, track=self.track)
        params = nl_mpc_params.copy()
        params.N = self.N
        params.dt = self.dt
        params.vectorize_constraints()

        controller = NL_MPC(simulator.model, self.track, params)
        controller.set_x_ref(np.tile([self.v_ref, 0., 0., 0., 0., 0.], (self.N + 1, 1)))
        controller.initialize()

        state = VehicleState(t=0.0, p=ParametricPose(s=0, x_tran=0, e_psi=0),
                             v=BodyLinearVelocity(v_long=1.2))
        action = VehicleActuation(u_a=0., u_steer=0.)
        q, u = simulator.model.state2q(state), simulator.model.input2u(action)
        controller.set_warm_start(np.tile(q, (self.N + 1, 1)), np.tile(u, (self.N, 1)))
        self.nl_mpc_controller = controller

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        if self.nl_mpc_controller is None or self.nl_mpc_controller.track is not self.track:
            self.set_warm_start()

        self.nl_mpc_controller.step(target_state, env_state=None)
        prediction = self.nl_mpc_controller.get_prediction().copy()
        prediction.s = prediction.s[:self.N]
        prediction.xy_cov = self._position_covariance()
        return prediction
