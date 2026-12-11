"""Compile the existing CasADi RK4 substep graph for JAX execution."""

import operator
from functools import lru_cache

import casadi as ca
import numpy as np


def compile_rk4(substep, substeps, platform='cpu'):
    try:
        import jax
    except ModuleNotFoundError as error:
        if error.name != 'jax':
            raise
        raise ImportError('Install vehicle-simulation[jax] to use the JAX RK4 backend.') from error

    try:
        device = jax.devices(platform)[0]
    except (RuntimeError, IndexError) as error:
        if platform != 'gpu':
            raise
        raise RuntimeError(
            'The jax-gpu backend requires a GPU-enabled JAX environment with a visible GPU.'
        ) from error

    return _compile_rk4(substep.serialize(), substeps, device)


@lru_cache(maxsize=8)
def _compile_rk4(substep_graph, substeps, device):
    import jax
    import jax.numpy as jnp

    substep = ca.Function.deserialize(substep_graph)
    enable_x64 = jax.enable_x64 if hasattr(jax, 'enable_x64') else jax.experimental.enable_x64
    operations = {
        ca.OP_ADD: operator.add,
        ca.OP_SUB: operator.sub,
        ca.OP_MUL: operator.mul,
        ca.OP_DIV: operator.truediv,
        ca.OP_NEG: operator.neg,
        ca.OP_TWICE: lambda value: 2 * value,
        ca.OP_INV: lambda value: 1 / value,
        ca.OP_SQ: jnp.square,
        ca.OP_SIN: jnp.sin,
        ca.OP_COS: jnp.cos,
        ca.OP_ATAN: jnp.arctan,
        ca.OP_ATAN2: jnp.arctan2,
        # SX comparisons produce scalar doubles, including in the piecewise curvature expression.
        ca.OP_LT: lambda lhs, rhs: jnp.asarray(lhs < rhs, dtype=jnp.float64),
        ca.OP_LE: lambda lhs, rhs: jnp.asarray(lhs <= rhs, dtype=jnp.float64),
    }
    if hasattr(ca, 'OP_FMOD'):
        operations[ca.OP_FMOD] = jnp.fmod
    if hasattr(ca, 'OP_MOD'):
        operations[ca.OP_MOD] = jnp.mod

    state_size, action_size = substep.nnz_in(0), substep.nnz_in(1)
    workspace_size = substep.sz_w()
    instructions = []
    for index in range(substep.n_instructions()):
        opcode = substep.instruction_id(index)
        source = substep.instruction_input(index)
        destination = substep.instruction_output(index)
        if opcode == ca.OP_CONST:
            value = substep.instruction_constant(index)
        elif opcode in (ca.OP_INPUT, ca.OP_OUTPUT):
            value = None
        else:
            if opcode not in operations:
                raise NotImplementedError(f'Unsupported CasADi operation in the JAX RK4 substep: {opcode}')
            value = operations[opcode]
        instructions.append((opcode, source, destination, value))

    def integrate(state, action):
        def advance(_, state):
            # Replay the SX instructions during tracing so XLA can compile their arithmetic.
            inputs = (state, action)
            workspace = [None] * workspace_size
            output = [None] * state_size
            for opcode, source, destination, value in instructions:
                if opcode == ca.OP_INPUT:
                    workspace[destination[0]] = inputs[source[0]][source[1]]
                elif opcode == ca.OP_OUTPUT:
                    output[destination[1]] = workspace[source[0]]
                elif opcode == ca.OP_CONST:
                    workspace[destination[0]] = value
                else:
                    workspace[destination[0]] = value(*(workspace[slot] for slot in source))
            return jnp.stack(output)

        return jax.lax.fori_loop(0, substeps, advance, state)

    sharding = jax.sharding.SingleDeviceSharding(device)
    with enable_x64():
        compiled = jax.jit(integrate, in_shardings=(sharding, sharding)).lower(
            jax.ShapeDtypeStruct((state_size,), np.float64),
            jax.ShapeDtypeStruct((action_size,), np.float64),
        ).compile()

    def step(state, action):
        state = np.asarray(state, dtype=np.float64)
        action = np.asarray(action, dtype=np.float64)
        with enable_x64():
            return np.asarray(compiled(state, action))

    return step
