"""Nonlinear trajectory-tracking MPC for the six-state Frenet model."""

import casadi as ca
import numpy as np

from vehicle_simulation.common.pytypes import VehiclePrediction
from vehicle_simulation.dynamics.models.dynamics_models import CasadiDynamicCLBicycle

from ._acados import acados_bounds, build_solver, make_ocp, set_box_bounds, solver_info, warm_start_arrays
from .abstract_controller import AbstractController
from .controller_types import NLMPCParams


class NL_MPC(AbstractController):
    def __init__(self, dynamics, racetrack, control_params=None):
        params = control_params if control_params is not None else NLMPCParams()
        if not isinstance(dynamics, CasadiDynamicCLBicycle) or (params.n, params.d) != (6, 2):
            raise ValueError('NL_MPC requires the six-state Frenet bicycle model and two vehicle inputs.')
        self.dynamics = dynamics
        self.track = racetrack
        self.control_params = params
        self.dt, self.N, self.n, self.d = params.dt, params.N, params.n, params.d
        self.slack = params.slack
        self.solver_name = 'nl_mpc'
        self.solver = None
        self.model = None
        self.initialized = False
        self.u_prev = np.zeros(self.d)
        self.x_pred = np.zeros((self.N + 1, self.n))
        self.u_pred = np.zeros((self.N, self.d))
        self.x_ws = self.u_ws = self.x_ref = None
        self.halfwidths = None
        self.state_input_prediction = VehiclePrediction()

    def _state_limits(self):
        params = self.control_params
        lower = np.array(params.state_lb, dtype=float, copy=True)
        upper = np.array(params.state_ub, dtype=float, copy=True)
        if self.slack:
            lower[5], upper[5] = -np.inf, np.inf
        return lower, upper

    def build_ocp(self):
        params = self.control_params
        ocp = make_ocp(self.solver_name, self.N, self.dt, params.optlevel)
        n, d = self.n, self.d
        fixed = n + d
        # With soft lane bounds, the initial slack is free and each input also
        # selects the next node's slack. This includes an independent terminal slack.
        x = ca.SX.sym('x', fixed + int(self.slack))
        u = ca.SX.sym('u', d + int(self.slack))
        p = ca.SX.sym('p', 2 * n + 2 * d + (3 if self.slack else 0))
        q, previous = x[:n], x[n:fixed]
        action = u[:d]
        rate = action - previous
        error = q - p[:n]
        cost = ca.dot(p[n:2*n], error**2)
        terminal_cost = cost
        cost += ca.dot(p[2*n:2*n+d], action**2) + ca.dot(p[2*n+d:2*n+2*d], rate**2)
        dynamics = ca.vertcat(self.dynamics.f_d_rk4(q, action, compact=True), action)

        lower, upper = self._state_limits()
        x_lower = np.r_[lower, params.input_lb]
        x_upper = np.r_[upper, params.input_ub]
        terminal_lower = np.r_[lower, np.full(d, -np.inf)]
        terminal_upper = np.r_[upper, np.full(d, np.inf)]
        u_lower, u_upper = params.input_lb, params.input_ub
        h = rate
        h_lower = params.input_rate_lb * self.dt
        h_upper = params.input_rate_ub * self.dt

        if self.slack:
            lane_slack = x[-1]
            slack_cost = p[-3] * lane_slack**2 + p[-2] * lane_slack
            cost += slack_cost
            terminal_cost += slack_cost
            lane = ca.vertcat(q[5] - lane_slack - p[-1], q[5] + lane_slack + p[-1])
            h = ca.vertcat(rate, lane)
            lane_lower, lane_upper = [-np.inf, 0.0], [0.0, np.inf]
            h_lower, h_upper = np.r_[h_lower, lane_lower], np.r_[h_upper, lane_upper]
            ocp.model.con_h_expr_e = lane
            ocp.constraints.lh_e, ocp.constraints.uh_e = acados_bounds(lane_lower), acados_bounds(lane_upper)

            dynamics = ca.vertcat(dynamics, u[-1])
            x_lower, x_upper = np.r_[x_lower, 0.0], np.r_[x_upper, np.inf]
            terminal_lower, terminal_upper = np.r_[terminal_lower, 0.0], np.r_[terminal_upper, np.inf]
            # The next slack is bounded at the next state, including the terminal state.
            u_lower, u_upper = np.r_[u_lower, -np.inf], np.r_[u_upper, np.inf]

        ocp.model.x, ocp.model.u, ocp.model.p = x, u, p
        ocp.model.disc_dyn_expr = dynamics
        ocp.parameter_values = np.zeros(p.numel())
        ocp.cost.cost_type = ocp.cost.cost_type_e = 'EXTERNAL'
        ocp.model.cost_expr_ext_cost = cost
        ocp.model.cost_expr_ext_cost_e = terminal_cost
        ocp.model.con_h_expr = h
        ocp.constraints.lh, ocp.constraints.uh = acados_bounds(h_lower), acados_bounds(h_upper)
        # Stage zero uses fixed-state bounds exclusively. Its free slack is
        # nonnegative through the stage-zero inequality.
        ocp.model.con_h_expr_0 = ca.vertcat(h, x[-1]) if self.slack else h
        ocp.constraints.lh_0 = acados_bounds(np.r_[h_lower, [0.] if self.slack else []])
        ocp.constraints.uh_0 = acados_bounds(np.r_[h_upper, [np.inf] if self.slack else []])
        set_box_bounds(ocp.constraints, 'x', x_lower, x_upper)
        set_box_bounds(ocp.constraints, 'u', u_lower, u_upper)
        set_box_bounds(ocp.constraints, 'x', terminal_lower, terminal_upper, '_e')

        ocp.constraints.idxbx_0 = np.arange(fixed)
        ocp.constraints.idxbxe_0 = np.arange(fixed)
        ocp.constraints.lbx_0 = np.zeros(fixed)
        ocp.constraints.ubx_0 = np.zeros(fixed)
        return ocp

    def initialize(self):
        if not self.initialized:
            ocp = self.build_ocp()
            self.solver = build_solver(ocp, self.control_params.solver_dir)
            self.model = ocp.model
            self.initialized = True

    def set_warm_start(self, x_ws, u_ws):
        self.x_ws, self.u_ws = warm_start_arrays(x_ws, u_ws, self.x_pred.shape, self.u_pred.shape)
        self.halfwidths = np.array([self.track.get_halfwidth(q[4]) for q in self.x_ws])

    def set_x_ref(self, x_ref):
        x_ref = np.array(x_ref, dtype=float, copy=True)
        if x_ref.shape != self.x_pred.shape:
            raise ValueError(f'Expected a state reference of shape {self.x_pred.shape}, got {x_ref.shape}.')
        self.x_ref = x_ref

    def solve(self, state, x_ref=None, input_prev=None):
        if not self.initialized:
            raise RuntimeError('Call initialize() before solving the NL_MPC problem.')
        if x_ref is not None:
            self.set_x_ref(x_ref)
        if self.x_ref is None:
            raise ValueError('Provide the state reference with set_x_ref() or solve(..., x_ref=...).')
        if input_prev is not None:
            self.u_prev = self.dynamics.input2u(input_prev)
        q, _ = self.dynamics.state2qu(state)
        params = self.control_params
        lower, upper = self._state_limits()
        initial = np.r_[q, self.u_prev]
        if not np.all(np.isfinite(initial) & (initial >= np.r_[lower, params.input_lb])
                      & (initial <= np.r_[upper, params.input_ub])):
            info = solver_info(self.solver, -1)
            info['return_status'] = 'Initial state or previous input outside the configured bounds'
            self.u_prev = self.u_pred[0].copy()
            return info

        if self.x_ws is None:
            x_ws = np.empty_like(self.x_pred)
            x_ws[0] = q
            for k in range(self.N):
                x_ws[k + 1] = np.asarray(self.dynamics.f_d_rk4(x_ws[k], self.u_prev)).ravel()
            self.set_warm_start(x_ws, np.tile(self.u_prev, (self.N, 1)))

        self.solver.constraints_set(0, 'lbx', initial)
        self.solver.constraints_set(0, 'ubx', initial)

        # The reference controller uses the last warm-start node's half-width
        # at every stage, including the terminal stage.
        slack_params = [params.Q_s, params.l_s, self.halfwidths[-1]] if self.slack else []
        slack_guess = np.maximum(np.abs(self.x_ws[:, 5]) - self.halfwidths[-1], 0)
        for k in range(self.N + 1):
            terminal = k == self.N
            weights = np.r_[params.Q_f, np.zeros(2 * self.d)] if terminal else np.r_[params.Q, params.R, params.R_d]
            previous = self.u_prev if k == 0 else self.u_ws[k - 1]
            x_guess = initial if k == 0 else np.r_[self.x_ws[k], previous]
            self.solver.set(k, 'x', np.r_[x_guess, [slack_guess[k]] if self.slack else []])
            self.solver.set(k, 'p', np.r_[self.x_ref[k], weights, slack_params])
            if not terminal:
                self.solver.set(k, 'u', np.r_[self.u_ws[k], [slack_guess[k + 1]] if self.slack else []])

        status = self.solver.solve()
        if status == 0:
            for k in range(self.N):
                self.x_pred[k] = self.solver.get(k, 'x')[:self.n]
                self.u_pred[k] = self.solver.get(k, 'u')[:self.d]
            self.x_pred[-1] = self.solver.get(self.N, 'x')[:self.n]
            tail = np.asarray(self.dynamics.f_d_rk4(self.x_pred[-1], self.u_pred[-1])).ravel()
            self.set_warm_start(np.vstack((self.x_pred[1:], tail)), np.vstack((self.u_pred[1:], self.u_pred[-1])))

        self.u_prev = self.u_pred[0].copy()
        return solver_info(self.solver, status)

    def step(self, vehicle_state, env_state=None):
        info = self.solve(vehicle_state)
        self.dynamics.u2input(vehicle_state.u, self.u_pred[0])
        self.dynamics.qu2prediction(self.state_input_prediction, self.x_pred, self.u_pred)
        self.state_input_prediction.t = vehicle_state.t
        return info

    def get_prediction(self):
        return self.state_input_prediction
