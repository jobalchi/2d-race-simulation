from vehicle_simulation.common.pytypes import VehiclePrediction

from ..base import BasePredictor


class NoPredictor(BasePredictor):
    """Return an empty prediction."""

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        return VehiclePrediction()
