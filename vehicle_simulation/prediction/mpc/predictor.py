from ..base import BasePredictor


class MPCPredictor(BasePredictor):
    """Return the trajectory supplied by the target's MPC."""

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        return tar_prediction
