"""Shared acados setup for the predictive controllers."""

import ctypes
import os
import re
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np


ACADOS_INFINITY = 1e10
ACADOS_MAXITER = 2


def configure_acados():
    """Use the acados installation beside the active virtual environment by default."""
    source = os.environ.get('ACADOS_SOURCE_DIR')
    if not source:
        local_install = Path(sys.prefix).parent / 'acados-v0.5.4'
        if not local_install.is_dir():
            raise RuntimeError('Set ACADOS_SOURCE_DIR to your acados installation. See README.md.')
        source = local_install
    source = Path(source).expanduser().resolve()
    os.environ['ACADOS_SOURCE_DIR'] = str(source)

    if sys.platform.startswith('linux'):
        lib_dir = source / 'lib'
        libraries = ['libblasfeo.so', 'libhpipm.so']
        if (lib_dir / 'libdaqp.so').is_file():
            libraries.append('libdaqp.so')
        for library in (*libraries, 'libacados.so'):
            ctypes.CDLL(str(lib_dir / library), mode=ctypes.RTLD_GLOBAL)


def make_ocp(name, horizon, dt, optlevel):
    try:
        from acados_template import AcadosOcp
    except ImportError as error:
        raise ImportError('Install the acados Python interface to use predictive controllers.') from error

    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
        raise ValueError('The solver name must be a valid C identifier.')
    if horizon < 1 or dt <= 0:
        raise ValueError('The controller requires a positive horizon and time step.')

    ocp = AcadosOcp()
    ocp.model.name = name
    opts = ocp.solver_options
    opts.N_horizon = horizon
    opts.tf = horizon * dt
    opts.integrator_type = 'DISCRETE'
    opts.cost_scaling = np.ones(horizon + 1)
    opts.nlp_solver_type = 'SQP'
    opts.hessian_approx = 'EXACT'
    opts.regularize_method = 'PROJECT'
    opts.globalization = 'MERIT_BACKTRACKING'
    opts.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    opts.hpipm_mode = 'ROBUST'
    opts.qp_solver_ric_alg = 0
    opts.nlp_solver_max_iter = 400
    opts.eval_residual_at_max_iter = True
    opts.tol = 1e-4
    opts.ext_fun_compile_flags = f'-O{optlevel}'
    return ocp


def set_box_bounds(constraints, field, lower, upper, suffix=''):
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if np.any(np.isnan(lower) | np.isnan(upper) | (lower > upper)):
        raise ValueError(f'Invalid bounds for {field}{suffix}.')
    indices = np.flatnonzero(np.isfinite(lower) | np.isfinite(upper))
    setattr(constraints, f'idxb{field}{suffix}', indices)
    setattr(constraints, f'lb{field}{suffix}', acados_bounds(lower[indices]))
    setattr(constraints, f'ub{field}{suffix}', acados_bounds(upper[indices]))


def acados_bounds(bounds):
    return np.nan_to_num(np.asarray(bounds, dtype=float), posinf=ACADOS_INFINITY, neginf=-ACADOS_INFINITY)


def build_solver(ocp, directory):
    from acados_template import AcadosOcpSolver
    from acados_template.utils import get_tera_exec_path

    renderer = Path(get_tera_exec_path())
    if not renderer.is_file():
        raise RuntimeError(f'acados template renderer not found at {renderer}. See the acados setup in README.md.')
    parent = Path(directory).expanduser().resolve() if directory else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    build_dir = Path(mkdtemp(prefix=f'{ocp.model.name}_', dir=parent))
    ocp.code_gen_opts.code_export_directory = str(build_dir / 'c_generated_code')
    return AcadosOcpSolver(ocp, json_file=str(build_dir / 'ocp.json'), verbose=False)


def load_solver(json_file):
    from acados_template import AcadosOcpSolver

    return AcadosOcpSolver(None, json_file=str(json_file), generate=False, build=False, verbose=False)


def solver_info(solver, status):
    return {
        'success': status == 0,
        'return_status': 'Successfully solved' if status == 0 else f'acados status {status}',
        'solve_time': float(solver.get_stats('time_tot')) if status >= 0 else None,
        'info': {'acados_status': status},
    }


def warm_start_arrays(x, u, x_shape, u_shape):
    x, u = np.array(x, dtype=float, copy=True), np.array(u, dtype=float, copy=True)
    if x.shape != x_shape or u.shape != u_shape:
        raise ValueError(f'Expected warm starts with shapes {x_shape} and {u_shape}; got {x.shape} and {u.shape}.')
    return x, u
