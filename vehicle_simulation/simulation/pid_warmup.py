"""Drive both vehicles with PID and seed MPCC from the recorded trajectory."""

import numpy as np

from vehicle_simulation.controllers import PIDLaneFollower
from vehicle_simulation.controllers.controller_types import PIDParams


def pid_warmup(track, states, simulators, controllers):
    """Yield the initial frame and each PID frame, seeding MPCC on the last step."""
    dt = simulators[0].model.dt
    steering = PIDParams(dt=dt)
    steering.default_steer_params()
    steering.Kp = 1
    speed = PIDParams(dt=dt)
    speed.default_speed_params()
    followers = []
    for state in states:
        track.local_to_global_typed(state)
        followers.append(PIDLaneFollower(state.v.v_long, state.p.x_tran, dt, steering, speed))
    track.update_curvature(states[1])
    yield tuple(state.copy() for state in states)

    histories = [[] for _ in states]
    steps = max(controller.N for controller in controllers) + 1
    for step in range(1, steps + 1):
        for follower, state in zip(followers, states):
            follower.step(state)
        for simulator, state in zip(simulators, states):
            simulator.step(state)
        track.update_curvature(states[1])
        frame = tuple(state.copy() for state in states)
        for history, state in zip(histories, frame):
            history.append(state)

        if step == steps:
            for controller, simulator, history in zip(controllers, simulators, histories):
                tail = history[-controller.N:]
                q = np.asarray([simulator.model.state2q(state) for state in tail])
                u = np.asarray([simulator.model.input2u(state.u) for state in tail])
                controller.set_warm_start(np.column_stack((q, q[:, 7], q[:, 7])),
                                          np.column_stack((u, q[:, 0])))
        yield frame
