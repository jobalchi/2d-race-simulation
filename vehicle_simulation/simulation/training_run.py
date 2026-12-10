"""Run the original PID/MPCC training scenario with reusable acados solvers."""

import numpy as np

from vehicle_simulation.controllers import MPCC
from vehicle_simulation.controllers._acados import ACADOS_MAXITER
from vehicle_simulation.controllers.default_configs import mpcc_ego_params, mpcc_tv_params
from vehicle_simulation.dynamics.default_configs import ego_dynamics_config, tar_dynamics_config
from vehicle_simulation.prediction.gp.dataset import SimulationLog

from .dynamics_simulator import DynamicsSimulator
from .pid_warmup import pid_warmup


TARGET_POLICY = 'aggressive_blocking'


class TrainingSimulator:
    """Use a single pair of dynamic-track MPCC solvers for all runs in this worker."""

    def __init__(self, reference_track, solver_paths=None):
        self.configs = ego_dynamics_config.copy(), tar_dynamics_config.copy()
        self.track = reference_track
        self.simulators = self._simulators(reference_track)
        self.controllers = []
        for i, (name, simulator, preset) in enumerate(zip(
            ('training_ego', 'training_target'), self.simulators, (mpcc_ego_params, mpcc_tv_params)
        )):
            controller = MPCC(simulator.model, reference_track, preset.copy(), name=name)
            controller.initialize(solver_json=None if solver_paths is None else solver_paths[i])
            self.controllers.append(controller)
        self.solver_paths = tuple(controller.solver_json for controller in self.controllers)
        self.horizon = self.controllers[0].N
        self.prediction_covariance = np.broadcast_to(np.diag([0.001, 0.001]), (self.horizon + 1, 2, 2))

    def _simulators(self, track):
        return [DynamicsSimulator(0.0, config, track=track) for config in self.configs]

    def _reset(self, track):
        if track is not self.track:
            self.simulators = self._simulators(track)
            self.track = track
        for controller, simulator in zip(self.controllers, self.simulators):
            controller.reset_for_track(simulator.model, track)

    def _pid_warm_start(self, scenario):
        states = [scenario.ego_init_state.copy(), scenario.tar_init_state.copy()]
        ego_history, target_history = [], []
        for ego, target in pid_warmup(self.track, states, self.simulators, self.controllers):
            ego_history.append(ego)
            target_history.append(target)
        return states, [ego_history, target_history]

    def _advance(self, states, histories):
        for simulator, state in zip(self.simulators, states):
            simulator.step(state)
        self.track.update_curvature(states[1])
        for state, history in zip(states, histories):
            history.append(state.copy())

    def run(self, scenario, max_time=20.0):
        self._reset(scenario.track)
        states, (ego_log, target_log) = self._pid_warm_start(scenario)
        ego, target = states
        ego_controller, target_controller = self.controllers
        ego_plans = [None] * (self.horizon + 1)
        target_plans = [None] * (self.horizon + 1)
        ego_plan = target_plan = None
        finish_distance = 1.9 * scenario.length

        while ego.t < max_time and max(ego.p.s, target.p.s) < finish_distance:
            info, _, status = target_controller.step(target, tv_state=ego, tv_pred=ego_plan, policy=TARGET_POLICY)
            if not info['success'] and status != ACADOS_MAXITER:
                break
            ego_controller.step(ego, tv_state=target, tv_pred=target_plan)

            target_plan = target_controller.get_prediction()
            ego_plan = ego_controller.get_prediction()
            for plan, state in zip((ego_plan, target_plan), states):
                plan.t = state.t
                plan.xy_cov = self.prediction_covariance

            self._advance(states, (ego_log, target_log))
            ego_plans.append(ego_plan)
            target_plans.append(target_plan)

        return SimulationLog(scenario, ego_log, target_log, ego_plans, target_plans)
