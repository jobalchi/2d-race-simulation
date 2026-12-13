"""Run a Monza race with DKL posterior updates every five seconds after PID warm-up."""

import argparse
import math
from pathlib import Path

import numpy as np

from vehicle_simulation.common.pytypes import BodyLinearVelocity, ParametricPose, VehicleState
from vehicle_simulation.common.tracks.track import get_track
from vehicle_simulation.controllers import MPCC
from vehicle_simulation.controllers._acados import configure_acados
from vehicle_simulation.controllers.default_configs import mpcc_ego_params, mpcc_tv_params
from vehicle_simulation.dynamics.default_configs import ego_dynamics_config, tar_dynamics_config
from vehicle_simulation.prediction import (
    ConstantAngularVelocityPredictor,
    ConstantVelocityPredictor,
    DKLPredictor,
    GPPredictor,
    KMDKLPredictor,
    MLPPredictor,
    MPCPredictor,
    NLMPCPredictor,
    NoPredictor,
    RolloutPredictor,
)
from vehicle_simulation.prediction.paths import default_checkpoint_path
from vehicle_simulation.prediction.trajectory_samples import DEFAULT_LEGACY_COV_FACTOR
from vehicle_simulation.simulation.dynamics_simulator import DynamicsSimulator
from vehicle_simulation.simulation.pid_warmup import pid_warmup
from vehicle_simulation.simulation.race_result import CAR_NAMES, RaceResult
from vehicle_simulation.visualization import replay_race


class OnlineDKLPredictor(DKLPredictor):
    """Collect measured one-step changes between successive MPCC frames."""

    def __init__(self, N, track, **options):
        super().__init__(N, track, **options)
        self.model.requires_grad_(False)
        self.batch_size = max(1, round(5.0 / self.dt))
        self.histories = []
        self.changes = []
        self.fantasy_model = None

    def observe(self, ego_state, target_state):
        from vehicle_simulation.prediction.features import vehicle_row

        super().observe(ego_state, target_state)
        self.target_before = vehicle_row(target_state)

    def record_transition(self, target_after):
        import torch

        from vehicle_simulation.prediction.dkl.online import condition_on_batch
        from vehicle_simulation.prediction.features import vehicle_row

        if len(self.history) < self.history.maxlen:
            return
        # get_prediction recorded history through t. Only the label uses t + dt.
        self.histories.append(torch.stack(tuple(self.history), dim=-1))
        self.changes.append([end - start for start, end in zip(self.target_before, vehicle_row(target_after))])
        if len(self.histories) == self.batch_size:
            self.fantasy_model = condition_on_batch(self.model, self.fantasy_model,
                                                    torch.stack(self.histories), self.changes)
            self.histories.clear()
            self.changes.clear()
            total = self.fantasy_model.train_targets.size(-1)
            print(f'DKL posterior updated at {target_after.t:.2f} s (+{self.batch_size}, {total} total)', flush=True)

    def _posterior(self, history):
        if self.fantasy_model is None:
            return super()._posterior(history)
        from gpytorch.distributions import MultitaskMultivariateNormal

        posterior = self.fantasy_model(self.model.encode(history))
        return MultitaskMultivariateNormal.from_batch_mvn(posterior)


PREDICTORS = {
    'rollout': RolloutPredictor,
    'constant-velocity': ConstantVelocityPredictor,
    'constant-angular-velocity': ConstantAngularVelocityPredictor,
    'gp': GPPredictor,
    'mlp': MLPPredictor,
    'dkl': OnlineDKLPredictor,
    'kmdkl': KMDKLPredictor,
    'nlmpc': NLMPCPredictor,
    'mpc': MPCPredictor,
    'none': NoPredictor,
}


def initial_state(track, distance, lateral):
    state = VehicleState(t=0.0, p=ParametricPose(s=distance, x_tran=lateral),
                         v=BodyLinearVelocity(v_long=0.95))
    track.local_to_global_typed(state)
    return state


def snapshot(states):
    return [[state.x.x, state.x.y, state.e.psi, state.p.s,
             math.hypot(state.v.v_long, state.v.v_tran)] for state in states]


def run_race(track, laps=1, max_time=None, predictor='dkl', gp_options=None, training_recorder=None,
             *, mlp_options=None, history_options=None):
    if predictor == 'gp' and not gp_options:
        raise ValueError('Provide a trained model or checkpoint in gp_options for GP prediction.')
    if predictor == 'mlp' and not mlp_options:
        raise ValueError('Provide a trained checkpoint in mlp_options for MLP prediction.')
    configure_acados()
    simulators = [DynamicsSimulator(0.0, config.copy(), track=track)
                  for config in (ego_dynamics_config, tar_dynamics_config)]
    controllers = []
    print('Preparing acados race controllers…', flush=True)
    solver_directory = Path(__file__).resolve().parent / 'vehicle_simulation/controllers/solvers/mpcc/monza'
    for name, sim, defaults in zip(CAR_NAMES, simulators, (mpcc_ego_params, mpcc_tv_params)):
        params = defaults.copy()
        params.all_tracks = False  # Use the full map of the known circuit for every horizon.
        controller = MPCC(sim.model, track, params, name=f'race_{name.lower()}')
        controller.initialize(cache_directory=solver_directory / name.lower())
        controllers.append(controller)

    states = [initial_state(track, 0.30, 0.18), initial_state(track, 2.95, -0.18)]
    ego, target = states
    warmup = pid_warmup(track, states, simulators, controllers)
    finish_times = [None, None]
    fallbacks = [0, 0]
    times = [0.0]
    first_frame = next(warmup)
    poses = [snapshot(first_frame)]
    prediction_frames = []
    dt = simulators[0].model.dt
    ego_controller, target_controller = controllers
    ego_uses_rollout = predictor == 'rollout'
    ego_uses_history = predictor in ('dkl', 'kmdkl')
    ego_uses_learned_model = predictor in ('gp', 'mlp') or ego_uses_history
    if ego_uses_rollout:
        options = {'N': ego_controller.N, 'simulator': simulators[1]}
    else:
        options = {'N': ego_controller.N, 'track': track, 'interval': dt}
        if predictor == 'nlmpc':
            options['v_ref'] = target_controller.control_params.vx_max
        elif predictor == 'gp':
            options.update(gp_options)
        elif predictor == 'mlp':
            options.update(mlp_options)
        elif ego_uses_history:
            options['checkpoint'] = default_checkpoint_path(predictor)
            options.update(history_options or {})
    ego_predictor = PREDICTORS[predictor](**options)
    if ego_uses_history:
        ego_predictor.observe(*first_frame)
    target_predictor = RolloutPredictor(simulators[0], N=target_controller.N)
    # Each rollout receives the input plan of the car it predicts.
    plan_receivers = (target_predictor, ego_predictor if ego_uses_rollout else None)
    finish_distance = laps * track.track_length
    if max_time is None:
        max_time = finish_distance / 0.65
    max_steps = math.ceil(max_time / dt)
    steps_per_report = max(1, round(1.0 / dt))

    print(f'Race started · {laps} lap(s), {track.track_length:.2f} m per lap', flush=True)
    for step in range(1, max_steps + 1):
        previous = [(state.p.s, state.t) for state in states]
        warmup_frame = next(warmup, None)
        if warmup_frame is not None:
            if ego_uses_history:
                ego_predictor.observe(*warmup_frame)
            prediction_frames.append((None, None))
        else:
            if ego_uses_rollout:
                predicted_target = ego_predictor.get_prediction(None, target, None)
            else:
                ego_plan = ego_controller.get_prediction()
                target_plan = target_controller.get_prediction()
                predicted_target = None
                if ego_uses_history or not ego_uses_learned_model or ego_plan.s is not None:
                    predicted_target = ego_predictor.get_prediction(ego.copy(), target.copy(), ego_plan, target_plan)
            predicted_ego = target_predictor.get_prediction(None, ego, None)
            predictions = (predicted_target, predicted_ego)
            # Each controller predicts the other car. Record by predicted car before either controller updates its plan.
            prediction_frames.append(tuple(pred.copy() if pred is not None else None for pred in reversed(predictions)))
            for i, controller in enumerate(controllers):
                other = 1 - i
                info, _, _ = controller.step(states[i], tv_state=states[other], tv_pred=predictions[i])
                rollout = plan_receivers[i]
                if rollout is not None:
                    rollout.set_input_plan(controller.u_pred[:, :2] if info['success'] else None)
                if not info['success']:
                    fallbacks[i] += 1
                if training_recorder is not None and i == 1:
                    training_recorder.record_frame(*states, target_plan_available=info['success'])
            for sim, state in zip(simulators, states):
                sim.step(state)
                track.update_curvature(state)
            if predictor == 'dkl':
                ego_predictor.record_transition(target)

        for i, (state, (prev_distance, prev_time)) in enumerate(zip(states, previous)):
            if finish_times[i] is None and prev_distance < finish_distance <= state.p.s:
                fraction = (finish_distance - prev_distance) / (state.p.s - prev_distance)
                finish_times[i] = prev_time + fraction * dt
                print(f'{CAR_NAMES[i]} finished in {finish_times[i]:.2f} s', flush=True)

        times.append(states[0].t)
        poses.append(snapshot(states))
        both_finished = all(finish is not None for finish in finish_times)
        if step % steps_per_report == 0 or step == max_steps or both_finished:
            print(f'Simulation time: {ego.t:.2f} / {max_steps * dt:.2f} s', flush=True)
        if both_finished:
            break

    if training_recorder is not None:
        # The final simulated state supplies the next-state label of the last frame.
        training_recorder.record_frame(*states)

    prediction_frames.append((None, None))  # The last state has no subsequent control step.
    return RaceResult(np.asarray(times), np.asarray(poses), tuple(finish_times), tuple(fallbacks),
                      laps, track.track_length, predictions=tuple(prediction_frames))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--laps', type=int, default=1, help='Number of laps (default: 1)')
    parser.add_argument('--max-time', type=float, help='Simulation time limit in seconds')
    parser.add_argument('--predictor', choices=tuple(PREDICTORS), default='dkl',
                        help='Ego prediction method (default: dkl). Only dkl updates its posterior online.')
    parser.add_argument('--gp-checkpoint', type=Path, default=default_checkpoint_path('gp'),
                        help='Trained GP checkpoint for --predictor gp (default: %(default)s)')
    parser.add_argument('--gp-samples', type=int, default=50, help='Number of GP trajectory samples')
    parser.add_argument('--gp-device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='PyTorch GP device (default: CUDA when available)')
    parser.add_argument('--gp-cov-factor', type=float, default=DEFAULT_LEGACY_COV_FACTOR,
                        help='GP legacy position uncertainty multiplier (default: %(default)s)')
    parser.add_argument('--gp-trusted-legacy', action='store_true', help='Allow loading a trusted legacy .pkl GP')
    parser.add_argument('--mlp-checkpoint', type=Path, default=default_checkpoint_path('mlp'),
                        help='Trained MLP checkpoint for --predictor mlp (default: %(default)s)')
    parser.add_argument('--mlp-samples', type=int, default=50, help='Number of MLP trajectory samples')
    parser.add_argument('--mlp-device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='PyTorch MLP prediction device (default: CUDA when available)')
    for kind in ('dkl', 'kmdkl'):
        parser.add_argument(f'--{kind}-checkpoint', type=Path, default=default_checkpoint_path(kind),
                            help=f'Trained {kind.upper()} checkpoint (default: %(default)s)')
        parser.add_argument(f'--{kind}-samples', type=int, default=25,
                            help=f'Number of {kind.upper()} trajectory samples')
        parser.add_argument(f'--{kind}-device', choices=('auto', 'cpu', 'cuda'), default='auto',
                            help=f'PyTorch {kind.upper()} device (default: CUDA when available)')
    parser.add_argument('--gp-training-data', type=Path, metavar='PATH.npz',
                        help='Save GP training inputs and measured one-step state changes')
    parser.add_argument('--speed', type=float, default=2.0, help='Replay speed multiplier (default: 2)')
    parser.add_argument('--save', type=Path, metavar='PATH.gif', help='Also save an animated GIF')
    parser.add_argument('--no-show', action='store_true', help='Run without opening a replay window')
    args = parser.parse_args(argv)
    if args.laps < 1:
        parser.error('--laps must be at least 1')
    for option, value in (('--speed', args.speed), ('--max-time', args.max_time)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f'{option} must be a finite positive value')
    if args.save is not None and args.save.suffix.lower() != '.gif':
        parser.error('--save expects a .gif path')
    if args.gp_training_data is not None and args.gp_training_data.suffix.lower() != '.npz':
        parser.error('--gp-training-data expects an .npz path')
    gp_options = None
    mlp_options = None
    history_options = None
    if args.predictor == 'gp':
        args.gp_checkpoint = args.gp_checkpoint.expanduser()
        if not args.gp_checkpoint.is_file():
            parser.error(f'GP checkpoint not found: {args.gp_checkpoint}. Train a model or use --gp-checkpoint.')
        if args.gp_samples < 2:
            parser.error('--gp-samples must be at least 2')
        if not math.isfinite(args.gp_cov_factor) or args.gp_cov_factor < 0:
            parser.error('--gp-cov-factor must be finite and nonnegative')
        if args.gp_checkpoint.suffix == '.pkl' and not args.gp_trusted_legacy:
            parser.error('Trusted legacy .pkl checkpoints require --gp-trusted-legacy')
        gp_options = dict(checkpoint=args.gp_checkpoint, M=args.gp_samples, cov_factor=args.gp_cov_factor,
                          trusted_legacy=args.gp_trusted_legacy)
        if args.gp_device != 'auto':
            gp_options['use_GPU'] = args.gp_device == 'cuda'
    elif args.predictor == 'mlp':
        checkpoint = args.mlp_checkpoint.expanduser()
        if not checkpoint.is_file():
            parser.error(f'MLP checkpoint not found: {checkpoint}. Train a model or use --mlp-checkpoint.')
        if args.mlp_samples < 2:
            parser.error('--mlp-samples must be at least 2')
        mlp_options = dict(checkpoint=checkpoint, M=args.mlp_samples)
        if args.mlp_device != 'auto':
            mlp_options['use_GPU'] = args.mlp_device == 'cuda'
    elif args.predictor in ('dkl', 'kmdkl'):
        kind = args.predictor
        checkpoint = getattr(args, f'{kind}_checkpoint').expanduser()
        samples = getattr(args, f'{kind}_samples')
        device = getattr(args, f'{kind}_device')
        if not checkpoint.is_file():
            parser.error(f'{kind.upper()} checkpoint not found: {checkpoint}. Train a model or use --{kind}-checkpoint.')
        if samples < 2:
            parser.error(f'--{kind}-samples must be at least 2')
        history_options = dict(checkpoint=checkpoint, M=samples)
        if device != 'auto':
            history_options['use_GPU'] = device == 'cuda'

    track = get_track('Monza_Track')
    recorder = None
    if args.gp_training_data is not None:
        from vehicle_simulation.prediction.dataset import TrainingRecorder

        recorder = TrainingRecorder(track)
    result = run_race(track, laps=args.laps, max_time=args.max_time, predictor=args.predictor,
                      gp_options=gp_options, training_recorder=recorder, mlp_options=mlp_options,
                      history_options=history_options)
    print(result.summary())
    if any(result.solver_fallbacks):
        print('Solver fallback steps:', dict(zip(CAR_NAMES, result.solver_fallbacks)))
    if recorder is not None:
        try:
            rows = recorder.save(args.gp_training_data)
        except ValueError as error:
            parser.exit(1, f'GP training data: {error}\n')
        print(f'Saved {rows} GP training rows to {args.gp_training_data}')
    if args.save is not None or not args.no_show:
        replay_race(track, result, speed=args.speed, save_path=args.save, show=not args.no_show)


if __name__ == '__main__':
    main()
