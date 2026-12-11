"""Load the history predictor trained with kernel metric learning."""

from ..dkl.predictor import DKLPredictor


class KMDKLPredictor(DKLPredictor):
    model_type = 'kmdkl'
