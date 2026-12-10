"""Generate raw GP training logs from randomized MPCC scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from multiprocessing import get_context
import os
from pathlib import Path

from vehicle_simulation.controllers._acados import configure_acados
from vehicle_simulation.prediction.gp.dataset import save_simulation_log
from vehicle_simulation.simulation.training_run import TARGET_POLICY, TrainingSimulator
from vehicle_simulation.simulation.training_scenario import TrainingScenarioGenerator


DEFAULT_LOG_DIRECTORY = Path('training_data') / TARGET_POLICY
_worker = None


def _available_cpu_count():
    if hasattr(os, 'process_cpu_count'):
        return os.process_cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def _start_worker(reference_track, solver_paths):
    global _worker
    configure_acados()
    _worker = TrainingSimulator(reference_track, solver_paths=solver_paths)


def _generate_log(job, simulator):
    scenario_id, scenario, output_dir, max_time = job
    log = simulator.run(scenario, max_time=max_time)
    path = output_dir / scenario.track_type / f'{scenario_id}.pkl'
    save_simulation_log(path, log)
    return path, log.N


def _worker_job(job):
    return _generate_log(job, _worker)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_LOG_DIRECTORY, help='Directory for curve/chicane logs')
    parser.add_argument('--runs', type=int, default=500, help='Number of randomized scenarios (default: 500)')
    parser.add_argument('--workers', type=int, default=_available_cpu_count(),
                        help='Number of simulation processes (default: %(default)s, based on available logical CPUs)')
    parser.add_argument('--seed', type=int, help='Seed for the original scenario sampling distributions')
    parser.add_argument('--max-time', type=float, default=20., help='Simulation time limit (default: 20 s)')
    args = parser.parse_args(argv)
    if args.runs < 1 or args.workers < 1:
        parser.error('--runs and --workers must be positive')
    if not math.isfinite(args.max_time) or args.max_time <= 0:
        parser.error('--max-time must be a finite positive number')

    configure_acados()
    generator = TrainingScenarioGenerator(seed=args.seed)
    output_dir = args.output_dir.expanduser().resolve()
    jobs = [(i, generator.generate(), output_dir, args.max_time) for i in range(args.runs)]
    reference_track = jobs[0][1].track
    workers = min(args.workers, args.runs)
    print(f'Preparing two acados solvers for {args.runs} scenarios on {workers} worker(s)…', flush=True)
    simulator = TrainingSimulator(reference_track)

    if workers == 1:
        for path, frames in (_generate_log(job, simulator) for job in jobs):
            print(f'{path} · {frames} frames', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                                 initializer=_start_worker, initargs=(reference_track, simulator.solver_paths)) as pool:
            for path, frames in pool.map(_worker_job, jobs):
                print(f'{path} · {frames} frames', flush=True)


if __name__ == '__main__':
    main()
