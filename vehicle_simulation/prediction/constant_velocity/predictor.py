import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction

from ..base import BasePredictor


class ConstantVelocityPredictor(BasePredictor):
    """Extrapolate the target's current global velocity and heading."""

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        target_state.update_global_velocity_from_body()
        elapsed = np.arange(self.N) * self.dt
        prediction = VehiclePrediction(
            t=target_state.t,
            x=target_state.x.x + elapsed * target_state.v_x,
            y=target_state.x.y + elapsed * target_state.v_y,
            psi=[target_state.e.psi] * self.N,
        )
        prediction.xy_cov = self._position_covariance()
        return prediction
