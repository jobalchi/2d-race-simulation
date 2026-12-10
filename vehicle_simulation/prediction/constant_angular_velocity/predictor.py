import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction

from ..base import BasePredictor


class ConstantAngularVelocityPredictor(BasePredictor):
    """Advance position and heading with constant speed and yaw rate."""

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        target_state.update_global_velocity_from_body()
        x = np.empty(self.N)
        y = np.empty(self.N)
        heading = np.empty(self.N)

        pos_x, pos_y = target_state.x.x, target_state.x.y
        velocity_x, velocity_y = target_state.v_x, target_state.v_y
        psi = target_state.e.psi
        yaw_step = self.dt * target_state.w.w_psi
        delta_psi = 0.0
        for i in range(self.N):
            x[i], y[i], heading[i] = pos_x, pos_y, psi
            cos_delta, sin_delta = np.cos(delta_psi), np.sin(delta_psi)
            pos_x += self.dt * (velocity_x * cos_delta - velocity_y * sin_delta)
            pos_y += self.dt * (velocity_x * sin_delta + velocity_y * cos_delta)
            delta_psi += yaw_step
            psi += yaw_step

        prediction = VehiclePrediction(t=target_state.t, x=x, y=y, psi=heading)
        prediction.xy_cov = self._position_covariance()
        return prediction
