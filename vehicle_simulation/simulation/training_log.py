"""Store and load raw simulation logs used for prediction training."""

from dataclasses import dataclass
from pathlib import Path
import pickle

from vehicle_simulation.common.files import atomic_output

from .training_scenario import ScenarioDefinition


@dataclass
class SimulationLog:
    scenario_def: ScenarioDefinition
    ego_states: list
    tar_states: list
    ego_preds: list
    tar_preds: list

    @property
    def N(self):
        return len(self.ego_states)


def save_simulation_log(path, log):
    with atomic_output(Path(path)) as stream:
        pickle.dump(log, stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_simulation_log(path, *, refresh_curvature=False):
    """Load a trusted log and optionally refresh each recorded frame's lookahead curvature."""
    with Path(path).open('rb') as stream:
        log = _SimulationLogReader(stream).load()
    if refresh_curvature:
        track = log.scenario_def.track
        for history in (log.ego_states, log.tar_states):
            for state in history:
                track.update_curvature(state)
    return log


class _SimulationLogReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'vehicle_simulation.prediction.gp.dataset' and name == 'SimulationLog':
            return SimulationLog
        if module == 'barcgp.common.utils.scenario_utils':
            if name == 'SimData':
                return SimulationLog
            if name == 'ScenarioDefinition':
                return ScenarioDefinition
        if module in {'barcgp.common.pytypes', 'barcgp.common.tracks.track_lib',
                      'barcgp.common.tracks.radius_arclength_track'}:
            module = module.replace('barcgp.', 'vehicle_simulation.', 1)
        return super().find_class(module, name)
