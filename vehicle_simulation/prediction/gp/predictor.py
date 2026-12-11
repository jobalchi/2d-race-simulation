"""Race-facing Gaussian-process trajectory prediction."""

import math

from ..base import BasePredictor
from ..trajectory_samples import DEFAULT_LEGACY_COV_FACTOR


class GPPredictor(BasePredictor):
    def __init__(self, N, track, policy_name=None, use_GPU=None, M=50, model=None,
                 cov_factor=DEFAULT_LEGACY_COV_FACTOR,
                 *, interval=0.1, checkpoint=None, trusted_legacy=False):
        super().__init__(N=N, track=track, interval=interval)
        try:
            from .checkpoint import GPControllerTrained
        except ModuleNotFoundError as error:
            if error.name not in ('torch', 'gpytorch'):
                raise
            raise ImportError("Install the GP dependencies with pip install '.[gp]'.") from error
        if M < 2:
            raise ValueError('GP prediction requires at least two trajectories for sample standard deviation.')
        if not math.isfinite(cov_factor) or cov_factor < 0:
            raise ValueError('GP legacy position uncertainty multiplier must be finite and nonnegative.')
        self.gp = GPControllerTrained(checkpoint if checkpoint is not None else policy_name,
                                      use_GPU, model, trusted_legacy=trusted_legacy)
        self.M = M
        self.cov_factor = cov_factor

    def get_prediction(self, ego_state, target_state, ego_prediction, tar_prediction=None):
        from .features import TrackCurvature, heading_aligned_uncertainty
        from .inference import _prediction

        if ego_state is None or ego_prediction is None or ego_prediction.s is None:
            raise ValueError('GP prediction requires the current ego state and a planned ego trajectory.')
        horizon = len(ego_prediction.x) if ego_prediction.x is not None else len(ego_prediction.s)
        if horizon != self.N:
            raise ValueError(f'The GP predictor expects {self.N} ego trajectory points, got {horizon}.')
        curvature = TrackCurvature.from_track(self.track, self.gp.device)
        mean, spread = self.gp._true_prediction_tensors(ego_state, target_state, ego_prediction, self.track, self.M,
                                                      curvature=curvature)
        covariance = heading_aligned_uncertainty(curvature, mean[:, 0], mean[:, 1], mean[:, 2], spread, self.cov_factor)
        prediction = _prediction(mean, spread, ego_state.t)
        prediction.xy_cov = covariance.detach().cpu().numpy()
        return prediction
