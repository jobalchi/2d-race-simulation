import importlib.util
import unittest

import numpy as np

from vehicle_simulation.common.pytypes import BodyLinearVelocity, ParametricPose, VehicleActuation, VehicleState
from vehicle_simulation.common.tracks.track import get_track
from vehicle_simulation.dynamics.models.model_types import DynamicBicycleConfig
from vehicle_simulation.prediction.rollout.predictor import RolloutPredictor
from vehicle_simulation.simulation.dynamics_simulator import DynamicsSimulator


@unittest.skipUnless(importlib.util.find_spec('jax'), 'the JAX extra is required')
class JaxRk4Tests(unittest.TestCase):
    def test_steps_and_rollouts_match_casadi_near_a_lap_boundary(self):
        track = get_track('Monza_Track')
        for model_name, substeps in (('dynamic_bicycle_full', 10), ('dynamic_bicycle_cl', 5)):
            with self.subTest(model=model_name, substeps=substeps):
                config = DynamicBicycleConfig(model_name=model_name, dt=0.1, M=substeps)
                reference = DynamicsSimulator(0.0, config, track)
                accelerated = DynamicsSimulator(0.0, config, track, rk4_backend='jax')

                state = VehicleState(t=0.2, p=ParametricPose(s=track.track_length - 0.01, x_tran=0.1, e_psi=0.03),
                                     v=BodyLinearVelocity(v_long=1.2, v_tran=-0.05),
                                     u=VehicleActuation(u_a=0.12, u_steer=-0.15))
                track.local_to_global_typed(state)
                expected, actual = state.copy(), state.copy()
                reference.step(expected)
                accelerated.step(actual)
                self.assertEqual(actual.t, expected.t)
                np.testing.assert_allclose(accelerated.model.state2q(actual), reference.model.state2q(expected),
                                           rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose([actual.x.x, actual.x.y, actual.e.psi],
                                           [expected.x.x, expected.x.y, expected.e.psi], rtol=1e-12, atol=1e-12)

                reference_rollout = RolloutPredictor(reference, N=5)
                accelerated_rollout = RolloutPredictor(accelerated, N=5)
                for plan in (None, [[0.4, 0.2], [-0.2, -0.1]]):
                    reference_rollout.set_input_plan(plan)
                    accelerated_rollout.set_input_plan(plan)
                    expected = reference_rollout.get_prediction(None, state, None)
                    actual = accelerated_rollout.get_prediction(None, state, None)
                    self.assertEqual(actual.t, expected.t)
                    for field in ('s', 'e_psi', 'x_tran', 'v_long', 'v_tran', 'psidot'):
                        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field),
                                                   rtol=1e-12, atol=1e-12)
