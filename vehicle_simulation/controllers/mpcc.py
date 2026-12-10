"""Head-to-head model predictive contouring control."""

from dataclasses import asdict

import casadi as ca
import numpy as np

from vehicle_simulation.common.obstacle_types import RectangleObstacle
from vehicle_simulation.common.pytypes import VehicleActuation, VehiclePrediction, VehicleState
from vehicle_simulation.dynamics.models.dynamics_models import CasadiDynamicBicycleFull

from ._acados import (
    ACADOS_MAXITER, acados_bounds, build_solver, load_solver, make_ocp, set_box_bounds, solver_info, warm_start_arrays,
)
from ._solver_cache import cached_solver
from .abstract_controller import AbstractController
from .controller_types import MPCCApproxFullModelParams


class MPCC(AbstractController):
    needs_env_state = True

    def __init__(self, dynamics, track, control_params=None, name=None, track_name=None):
        params = control_params if control_params is not None else MPCCApproxFullModelParams()
        if not isinstance(dynamics, CasadiDynamicBicycleFull) or (params.n, params.d) != (11, 3):
            raise ValueError('MPCC requires the nine-state full model, two progress states and three inputs.')
        self.dynamics = dynamics
        self.track = track
        self.track_name = track_name
        self.control_params = params
        self.dt, self.N, self.n, self.d = params.dt, params.N, params.n, params.d
        self.slack, self.all_tracks = params.slack, params.all_tracks
        self.lencar, self.widthcar = 0.36, 0.2
        self.half_width, self.track_length = track.half_width, track.track_length
        self.solver_name = name if name is not None else 'mpcc'
        self.solver = None
        self.solver_json = None
        self.model = None
        self.initialized = False
        self._reset_rollout()
        self.policy_map = {
            None: self.no_blocking_policy,
            'aggressive_blocking': self.aggressive_blocking_policy,
            'only_left': self.only_left_blocking_policy,
            'only_right': self.only_right_blocking_policy,
        }

    def _reset_rollout(self):
        self.u_prev = np.zeros(self.d)
        self.x_pred = np.zeros((self.N, self.n))
        self.u_pred = np.zeros((self.N, self.d))
        self.x_ws = self.u_ws = None
        self.n_sol_count = 0
        self.state_input_prediction = VehiclePrediction()

    def reset_for_track(self, dynamics, track):
        """Reuse a dynamic-track solver with unchanged vehicle dynamics settings."""
        if not self.all_tracks or dynamics.model_config is not self.dynamics.model_config:
            raise ValueError('Track reuse requires the dynamic-track solver and the same vehicle configuration.')
        self.dynamics, self.track = dynamics, track
        self.half_width, self.track_length = track.half_width, track.track_length
        self._reset_rollout()
        if self.initialized:
            self.solver.reset()

    def _state_limits(self):
        params = self.control_params
        return (np.r_[params.state_lb, params.state_lb[7], params.input_lb],
                np.r_[params.state_ub, params.state_ub[7], params.input_ub])

    def _vehicle_step(self, q, action, length, keys):
        if self.all_tracks:
            return self.dynamics.f_d_rk4_forces(q, length, keys, action, compact=True)
        return self.dynamics.f_d_rk4(q, action, compact=True)

    def build_ocp(self):
        params = self.control_params
        ocp = make_ocp(self.solver_name, self.N, self.dt, params.optlevel)
        x = ca.SX.sym('x', self.n + self.d)
        u = ca.SX.sym('u', self.d + (2 if self.slack else 0))
        p = ca.SX.sym('p', 55)
        keys = ca.reshape(p[:30], 6, 5).T
        (length, half_width, xref, xref_scale, std_x, std_y, obs_x, obs_y, obs_psi,
         obs_length, obs_width, inactive, qc, ql, qtheta, qxref, rd, rdelta, qcs, lcs,
         qts, qvmax, qcs_e, lcs_e, vlong_max_soft) = p[30:].elements()

        q, theta, previous = x[:9], x[9], x[self.n:]
        action = u[:self.d]
        rate = action - previous
        next_q = self._vehicle_step(q, action[:2], length, keys)
        ocp.model.disc_dyn_expr = ca.vertcat(next_q, theta + action[2] * self.dt, q[7], action)

        center_x, center_y, tangent = self.track.local_to_global_ca(theta, 0, 0, keys, length, self.all_tracks)
        dx, dy = center_x - q[3], center_y - q[4]
        sin_t, cos_t = ca.sin(tangent), ca.cos(tangent)
        contour_error = -sin_t * dx + cos_t * dy
        lag_error = cos_t * dx + sin_t * dy
        cost = (qc * contour_error**2 + ql * lag_error**2
                + rd * action[0]**2 + rdelta * action[1]**2
                - qtheta * previous[2] * self.dt + rd * rate[0]**2 + rdelta * rate[1]**2)
        cost += ca.if_else(xref == -20, 0, qxref * (-contour_error - xref)**2 / (1 + xref_scale)**2)

        obstacle_slack, safety_slack = (u[3], u[4]) if self.slack else (0, 0)
        hard_length = 0.2 * self.lencar * (1 - safety_slack / 10)
        hard_width = 0.2 * self.widthcar * (1 - safety_slack / 10)
        axis_a = obs_length / np.sqrt(2) + self.widthcar / 1.8 + hard_length + std_x * (1 - obstacle_slack)
        axis_b = obs_width / np.sqrt(2) + self.widthcar / 1.8 + hard_width + std_y * (1 - obstacle_slack)
        disk_spacing = self.lencar * 0.9 / 3
        offsets = ca.DM([-1.5, -0.5, 0.5, 1.5]) * disk_spacing
        disk_dx = obs_x - (q[3] + offsets * ca.cos(q[5]))
        disk_dy = obs_y - (q[4] + offsets * ca.sin(q[5]))
        sin_o, cos_o = ca.sin(obs_psi), ca.cos(obs_psi)
        collision = ((cos_o * disk_dx - sin_o * disk_dy)**2 / (axis_a**2 + 0.0001)
                     + (sin_o * disk_dx + cos_o * disk_dy)**2 / (axis_b**2 + 0.001))
        collision = ca.if_else(inactive == 1, 2 * ca.SX.ones(4), collision)

        action_lower, action_upper = params.input_lb, params.input_ub
        if self.slack:
            avg_std = (std_x + std_y) / 2
            cost += ca.if_else(ca.logic_or(inactive, avg_std == 0), 0,
                               (qcs * obstacle_slack**2 + lcs * obstacle_slack)
                               / ca.if_else(avg_std == 0, 1, avg_std))
            cost += ca.if_else(inactive, 0, qcs_e * safety_slack**2 + lcs_e * safety_slack)
            cost += ca.fmax(q[0] - vlong_max_soft, 0)**2 * qvmax
            cost += ca.fmax(ca.fabs(contour_error) - (half_width - self.widthcar), 0)**2 * qts
            action_lower, action_upper = np.r_[action_lower, 0., 0.], np.r_[action_upper, 1., 15.]

        ocp.model.x, ocp.model.u, ocp.model.p = x, u, p
        ocp.parameter_values = self._stage_parameters(self._track_keys(0), -20, 0, None, 0, False)
        ocp.cost.cost_type = ocp.cost.cost_type_e = 'EXTERNAL'
        ocp.model.cost_expr_ext_cost = cost
        # There are N original cost/control stages. The additional acados
        # terminal node is free and carries no cost or constraints.
        ocp.model.cost_expr_ext_cost_e = ca.SX(0)
        ocp.model.con_h_expr_0 = ocp.model.con_h_expr = ca.vertcat(collision, rate)
        ocp.constraints.lh_0 = ocp.constraints.lh = acados_bounds(np.r_[np.ones(4), params.input_rate_lb * self.dt])
        ocp.constraints.uh_0 = ocp.constraints.uh = acados_bounds(np.r_[np.full(4, np.inf), params.input_rate_ub * self.dt])
        set_box_bounds(ocp.constraints, 'x', *self._state_limits())
        set_box_bounds(ocp.constraints, 'u', action_lower, action_upper)
        ocp.constraints.x0 = np.zeros(x.numel())
        return ocp

    def initialize(self, *, solver_json=None, cache_directory=None):
        if solver_json is not None and cache_directory is not None:
            raise ValueError('Provide either a solver JSON or a cache directory.')
        if not self.initialized:
            ocp = self.build_ocp()
            if solver_json is not None:
                self.solver = load_solver(solver_json)
                self.solver_json = solver_json
            elif cache_directory is not None:
                configuration = {
                    'track_length': float(self.track_length),
                    'track_half_width': float(self.half_width),
                    'track_key_points': self.track.key_pts,
                    'car_dimensions': [self.lencar, self.widthcar],
                    'vehicle_model': asdict(self.dynamics.model_config),
                    'all_tracks': self.all_tracks,
                    'horizon': self.N,
                    'time_step': self.dt,
                }
                self.solver, self.solver_json = cached_solver(ocp, cache_directory, configuration)
            else:
                self.solver = build_solver(ocp, self.control_params.solver_dir)
                self.solver_json = ocp.code_gen_opts.json_file
            self.model = ocp.model
            self._feasibility_tolerance = np.array([ocp.solver_options.nlp_solver_tol_eq,
                                                    ocp.solver_options.nlp_solver_tol_ineq])
            self._integrate = ca.Function('mpcc_discrete', [self.model.x, self.model.u, self.model.p],
                                          [self.model.disc_dyn_expr])
            self.initialized = True

    def set_warm_start(self, x_ws, u_ws):
        self.x_ws, self.u_ws = warm_start_arrays(x_ws, u_ws, self.x_pred.shape, self.u_pred.shape)

    def get_prediction(self):
        return self.state_input_prediction.copy()

    def _track_keys(self, distance):
        keys = self.track.key_pts
        if len(keys) < 5:
            return keys[np.minimum(np.arange(5), len(keys) - 1)]
        distance %= self.track_length
        start = np.searchsorted(keys[:, 3], distance, side='right') - 2
        indices = (start + np.arange(5)) % len(keys)
        # The piecewise CasADi functions expect ascending distances at seams.
        return keys[np.sort(indices)]

    def _stage_parameters(self, keys, xref, scale, obstacle, stage, blocking):
        params = self.control_params
        inactive = obstacle is None or obstacle.h == 0 or (blocking and stage > 0)
        if obstacle is None:
            obs = [0., 0., 0., 0., 0., 0., 0.]
        else:
            obs = [obstacle.std_local_x, obstacle.std_local_y, obstacle.xc, obstacle.yc,
                   obstacle.psi, obstacle.h, obstacle.w]
        return np.r_[keys.ravel(), self.track_length, self.half_width, xref, scale, obs, float(inactive),
                     params.Qc, params.Ql, params.Q_theta, params.Q_xref, params.R_d, params.R_delta,
                     params.Q_cs / (1 + 2 * stage), params.l_cs / (1 + 2 * stage), params.Q_ts,
                     params.Q_vmax, params.Q_cs_e, params.l_cs_e, params.vlong_max_soft]

    def _next_guess(self, state, previous, action, params):
        slack = [0., 0.] if self.slack else []
        result = self._integrate(np.r_[state, previous], np.r_[action, slack], params)
        return np.asarray(result).ravel()

    def _rebuild_warm_start(self, initial, stage_params):
        """Roll out the unused plan from the measured state after a failed solve."""
        # The applied fallback used u_pred[n_sol_count] on the previous step.
        remaining = self.u_pred[self.n_sol_count + 1:]
        if self.state_input_prediction.s is None or not len(remaining):
            remaining = self.u_prev[None, :]

        params = self.control_params
        rate_lower = params.input_rate_lb * self.dt
        rate_upper = params.input_rate_ub * self.dt
        x_ws = np.empty_like(self.x_pred)
        u_ws = np.empty_like(self.u_pred)
        x_ws[0] = initial[:self.n]
        previous = self.u_prev
        for k, p in enumerate(stage_params):
            desired = remaining[min(k, len(remaining) - 1)]
            lower = np.maximum(params.input_lb, previous + rate_lower)
            upper = np.minimum(params.input_ub, previous + rate_upper)
            u_ws[k] = np.clip(desired, lower, upper)
            if k + 1 < self.N:
                x_ws[k + 1] = self._next_guess(x_ws[k], previous, u_ws[k], p)[:self.n]
            previous = u_ws[k]
        self.set_warm_start(x_ws, u_ws)

    def solve(self, state, s0, x_ref, xref_scale, obstacle, blocking):
        if not self.initialized:
            raise RuntimeError('Call initialize() before solving the MPCC problem.')
        x_ref = np.asarray(x_ref, dtype=float)
        if x_ref.shape != (self.N,) or len(obstacle) < self.N:
            raise ValueError('Provide one reference and one obstacle entry per MPCC stage.')
        q = self.dynamics.state2q(state)
        initial = np.r_[q, state.p.s, state.p.s, self.u_prev]
        lower, upper = self._state_limits()
        if not np.all(np.isfinite(initial) & (initial >= lower) & (initial <= upper)):
            return self._result(-1, 'Initial state or previous input outside the configured bounds')

        keys = self._track_keys(state.p.s)
        stage_params = [self._stage_parameters(keys, x_ref[k], xref_scale, obstacle[k], k, blocking)
                        for k in range(self.N)]
        if self.n_sol_count:
            self._rebuild_warm_start(initial, stage_params)
        elif self.x_ws is None:
            x_ws = np.empty_like(self.x_pred)
            x_ws[0] = initial[:self.n]
            for k in range(1, self.N):
                x_ws[k] = self._next_guess(x_ws[k - 1], self.u_prev, self.u_prev, stage_params[k - 1])[:self.n]
            self.set_warm_start(x_ws, np.tile(self.u_prev, (self.N, 1)))

        self.solver.constraints_set(0, 'lbx', initial)
        self.solver.constraints_set(0, 'ubx', initial)
        slack_guess = [0., 0.] if self.slack else []
        for k, p in enumerate(stage_params):
            self.solver.set(k, 'p', p)
            self.solver.set(k, 'x', initial if k == 0 else np.r_[self.x_ws[k], self.u_ws[k - 1]])
            self.solver.set(k, 'u', np.r_[self.u_ws[k], slack_guess])
        previous = self.u_ws[-2] if self.N > 1 else self.u_prev
        terminal = self._next_guess(self.x_ws[-1], previous, self.u_ws[-1], stage_params[-1])
        self.solver.set(self.N, 'x', terminal)
        self.solver.set(self.N, 'p', stage_params[-1])

        status = self.solver.solve()
        accepted_last_iterate = False
        if status == ACADOS_MAXITER:
            # Recompute for cached solvers built without final residual evaluation.
            residuals = self.solver.get_residuals(recompute=True)
            accepted_last_iterate = np.all(np.isfinite(residuals)) and np.all(
                residuals[1:3] <= self._feasibility_tolerance)
        if status == 0 or accepted_last_iterate:
            states = np.asarray([self.solver.get(k, 'x') for k in range(self.N + 1)])
            inputs = np.asarray([self.solver.get(k, 'u') for k in range(self.N)])
            if accepted_last_iterate and not (np.all(np.isfinite(states)) and np.all(np.isfinite(inputs))
                                              and np.all(np.abs(states[0] - initial) <= self._feasibility_tolerance[0])):
                return self._result(status)
            self.x_pred[:] = states[:-1, :self.n]
            self.u_pred[:] = inputs[:, :self.d]
            self.set_warm_start(states[1:, :self.n],
                                np.vstack((self.u_pred[1:], self.u_pred[-1])))
            self.dynamics.qu2prediction(self.state_input_prediction, self.x_pred, self.u_pred)
            self.state_input_prediction.t = state.t
        return self._result(status, accepted_last_iterate=accepted_last_iterate)

    def _result(self, status, message=None, *, accepted_last_iterate=False):
        if status == 0 or accepted_last_iterate:
            self.n_sol_count = 0
        else:
            self.n_sol_count += 1
        command = self.u_pred[self.n_sol_count] if self.n_sol_count < self.N else np.zeros(self.d)
        self.u_prev = command.copy()
        control = VehicleActuation()
        self.dynamics.u2input(control, command)
        info = solver_info(self.solver, status)
        if accepted_last_iterate:
            info['success'] = True
            info['return_status'] = 'Accepted feasible last iterate after reaching the maximum iterations'
            info['info']['accepted_last_iterate'] = True
        if message is not None:
            info['return_status'] = message
        return control, info, status

    def _prediction_obstacles(self, target, prediction):
        obstacles = [None] * self.N
        if target is None or prediction is None or target.t is None or prediction.t is None:
            return obstacles
        offset = 0
        while prediction.t + offset * self.dt < target.t - 0.5 * self.dt:
            offset += 1
        local = all(seq is not None and len(seq) for seq in (prediction.s, prediction.x_tran))
        global_pose = all(seq is not None and len(seq) for seq in (prediction.x, prediction.y, prediction.psi))
        if not global_pose and not (local and prediction.e_psi is not None and len(prediction.e_psi)):
            return obstacles

        pose = (prediction.x, prediction.y, prediction.psi) if global_pose else (
            prediction.s, prediction.x_tran, prediction.e_psi)
        count = min(self.N, *(len(seq) for seq in pose))
        if local:
            count = min(count, len(prediction.s), len(prediction.x_tran))
        covariance = prediction.xy_cov
        if covariance is not None:
            covariance = np.asarray(covariance).reshape(-1, 2, 2)
        for stage, index in enumerate(range(offset, count)):
            coord = tuple(seq[index] for seq in pose)
            x, y, heading = coord if global_pose else self.track.local_to_global(coord)
            s, lateral = (prediction.s[index], prediction.x_tran[index]) if local else (0., 0.)
            std = np.zeros(2)
            if covariance is not None and index < len(covariance):
                std = self.control_params.num_std_deviations * np.sqrt(covariance[index].diagonal())
            obstacles[stage] = RectangleObstacle(xc=x, yc=y, psi=heading, s=s, x_tran=lateral,
                                                  h=self.lencar, w=self.widthcar,
                                                  std_local_x=std[0], std_local_y=std[1])
        return obstacles

    def step(self, ego_state, tv_state=None, tv_pred=None, policy=None, logger=None, num_lap=0):
        ego = ego_state.copy()
        target = tv_state.copy() if tv_state is not None else None
        lap_distance = self.track_length * num_lap
        ego.p.s += lap_distance
        if target is not None:
            target.p.s += lap_distance
            target.p.s = min((target.p.s, target.p.s + self.track_length, target.p.s - self.track_length),
                             key=lambda s: abs(s - ego.p.s))
        reference, blocking = self.policy_map[policy](ego, target)
        scale = max(ego.p.s - target.p.s, 0) if target is not None else 0
        obstacles = self._prediction_obstacles(target, tv_pred)
        control, info, status = self.solve(ego, ego.p.s, np.full(self.N, reference), scale, obstacles, blocking)
        ego_state.u.u_a, ego_state.u.u_steer = control.u_a, control.u_steer
        if logger is not None and target is not None:
            logger(f'X current: {target.x.x}')
            logger(f'X obs: {obstacles[0].xc if obstacles[0] is not None else 0}')
        return info, blocking, status

    def aggressive_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                                   tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs.
        """
        if tv_state is not None and tv_state.p.s < ego_state.p.s:
            blocking = True
            xt = tv_state.p.x_tran
            x_ref = np.sign(xt) * min(self.track.half_width, abs(float(xt)))
        else:
            # non-blocking mode
            x_ref = -20
            blocking = False
        return x_ref, blocking

    def only_right_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                                   tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs if TV is on the right
        """
        if tv_state is not None and tv_state.p.s < ego_state.p.s:
            blocking = True
            if tv_state.p.x_tran < ego_state.p.x_tran:
                xt = tv_state.p.x_tran
                x_ref = np.sign(xt) * min(self.track.half_width, abs(float(xt)))
            else:
                x_ref = -20
        else:
            # non-blocking mode
            x_ref = -20
            blocking = False
        return x_ref, blocking

    def only_left_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                                  tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs if TV is on the right
        """
        if tv_state is not None and tv_state.p.s < ego_state.p.s:
            blocking = True
            if tv_state.p.x_tran > ego_state.p.x_tran:
                xt = tv_state.p.x_tran
                x_ref = np.sign(xt) * min(self.track.half_width, abs(float(xt)))
            else:
                x_ref = -20
        else:
            # non-blocking mode
            x_ref = -20
            blocking = False
        return x_ref, blocking

    def no_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                           tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs if TV is on the right
        """
        if tv_state is not None and ego_state.p.s > tv_state.p.s+0.1:
            return -20, True
        return -20, False

    def get_reference_d_ca(self, s, s_ob, x_tran_ob, track_width, left=False):
        dmax = (left * track_width - left * x_tran_ob) / 2
        length = 1 * self.lencar
        dslope1 = dmax / (length) * (s - (s_ob - length))
        dslope2 = -dmax / (length) * (s - (s_ob + length)) + dmax
        return ca.if_else(ca.logic_or(s < s_ob - length, s > s_ob + length), 0,
                          ca.if_else(ca.logic_and(s > s_ob - length, s < s_ob + length), dmax,
                                     ca.if_else(s < s_ob, dslope1, dslope2)))

    def get_corridor(self, s, s_ob, x_tran_ob, track_width, left=True):
        length = 1 * self.lencar
        track_min = - track_width
        track_max = track_width
        dslope1 = ca.if_else(left, (x_tran_ob - track_min) / (length) * (s - (s_ob - length)) + track_min,
                             (x_tran_ob - track_max) / (length) * (s - (s_ob - length)) + track_max)
        dslope2 = ca.if_else(left, (track_min - x_tran_ob) / (length) * (s - (s_ob + length)) + x_tran_ob,
                             (track_max - x_tran_ob) / (length) * (s - (s_ob + length)) + x_tran_ob)
        tran_min = ca.if_else(ca.logic_or(s < s_ob - length, s > s_ob + length), track_min, ca.if_else(left, ca.if_else(
            ca.logic_and(s > s_ob - length, s < s_ob + length), x_tran_ob, ca.if_else(s < s_ob, dslope1, dslope2)),
                                                                                                       track_min))
        tran_max = ca.if_else(ca.logic_or(s < s_ob - length, s > s_ob + length), track_max, ca.if_else(left, track_max,
                                                                                                       ca.if_else(
                                                                                                           ca.logic_and(
                                                                                                               s > s_ob - length,
                                                                                                               s < s_ob + length),
                                                                                                           x_tran_ob,
                                                                                                           ca.if_else(
                                                                                                               s < s_ob,
                                                                                                               dslope1,
                                                                                                               dslope2))))

        return tran_min, tran_max


MPCC_H2H_approx = MPCC
