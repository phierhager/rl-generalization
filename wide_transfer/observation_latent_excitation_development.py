"""Separate coherent latent-state exploration from persistent event features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.discovery_reset_scope_study import available_scope
from wide_transfer import observation_binding_development as binding
from wide_transfer import observation_binding_transfer_external as disclosed
from wide_transfer import observation_refit_transfer_external as recent
from wide_transfer import paired_history_assignment_study as coordinated
from wide_transfer import public_cue_transfer_external_panel as controls
from wide_transfer import stream_history_development as fitting


NAMESPACE = 'disclosed-latent-context-excitation-and-return-credit'
FIT, ASSESS = binding.CURRENT, binding.ASSESS
ENGINEERING, DRAWS = 2290999, tuple(range(2291100, 2291112))
RAW, PAIRED = 'last_reading_assignment', 'coordinated_distinct_reading_assignment'
DECAY, MEMORY, LONG = 'decaying_history', 'onset_history_interaction', 'longer_onset_history'
TERMINAL, TEACHER = 'terminal', 'public_decision_witness'
ARMS = (*(arm + (TERMINAL,) for arm in product((RAW, PAIRED), (DECAY, MEMORY, LONG))),
        (PAIRED, MEMORY, TEACHER), (PAIRED, LONG, TEACHER))


class Coordinated(coordinated.PairedHistory):
    """Assign distinct commands to retained event identities on every protected reset."""

    def start(self, observation):
        state = super().start(observation)
        self.contrast = True
        return state


class OnsetMemory(fitting.StreamHistory):
    """Keep prior distinct readings and their interaction with the current event."""

    depth = 2

    def __init__(self, episodes, commands, horizon, mode, vocabulary=None):
        super().__init__(episodes, commands, horizon, mode, vocabulary)
        self.width = self.readings.unknown + 1
        self.base_size = super().features(super().start(episodes[0][0][0])).size

    def start(self, observation):
        return (*super().start(observation), (self.readings.unknown,) * self.depth)

    def advance(self, state, command, observation):
        base, history = state[:-1], state[-1]
        current = super().advance(base, command, observation)
        if current[0] != base[0]:
            history = (base[0], *history[:-1])
        return (*current, history)

    def features(self, state):
        base, history = state[:-1], state[-1]
        current, _, _, dwell, _, _ = base
        unknown = self.readings.unknown
        vector = np.zeros(self.base_size + self.depth * self.width**2)
        vector[:self.base_size] = super().features(base)
        if dwell == 0 and current != unknown:
            for lag, prior in enumerate(history):
                if prior != unknown:
                    vector[self.base_size + (lag * self.width + current) * self.width + prior] = 1.
        return vector


class LongerOnsetMemory(OnsetMemory):
    depth = 8


def evaluate(case):
    name, (family, law, draw) = case
    panel = import_module(name)
    seed = f'{NAMESPACE}:{family}:{draw}'
    world = panel.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        safe = (capability is not None and world.interface.can_preserve_retreat
                and available_scope(capability.catalogue))
        if world.spent or safe != panel.FAMILIES[family].qualified:
            raise ValueError('authenticate the protected interface before collecting any fitting evidence')
    finally:
        world.close()
    if not safe:
        return [dict(family=family, law=law, draw=draw, assignment=assignment, representation=representation,
                     evidence=evidence, refused=True, fit_charge=0, assessment_charge=0)
                for assignment, representation, evidence in ARMS]
    protected = binding.comparison.protected
    floor = panel.FAMILIES[family].baseline
    scale = panel.ceiling(family, law)-floor
    rows = []
    for actor_name, assignment in ((RAW, binding.exploration.Repeated), (PAIRED, Coordinated)):
        def collection(trials, capability):
            reference = panel.reference(trials.world)
            commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
            policy = binding.fitted.DeadlineController(assignment(commands, reference.fallback, f'{seed}:fit-policy'))
            return binding.fitted.histories(trials.gather(policy, FIT, 'fit')), commands, reference, trials.span-1

        (data, commands, reference, horizon), fit_charge = protected(panel, family, law, f'{seed}:fit', FIT, collection)
        fitting_returns = [raw for _, _, raw in data]
        diagnostics = dict(above_reference_fit=sum(raw > floor for raw in fitting_returns),
                           mean_fit_gain=(mean(fitting_returns) - floor) / scale,
                           max_fit_gain=(max(fitting_returns) - floor) / scale,
                           fit_sha256=sha256(json.dumps(data, separators=(',', ':'), allow_nan=False).encode()).hexdigest())
        public_witness = SimpleNamespace(template=controls, TASKS=panel.TASKS)
        diagnostics['witness_direction_energy'] = coordinated.development.targeted_variation(
            public_witness, family, law, data, commands, horizon)
        for representation_name, kind in ((DECAY, fitting.StreamHistory), (MEMORY, OnsetMemory), (LONG, LongerOnsetMemory)):
            if representation_name != DECAY and actor_name == PAIRED:
                features, (weights, teacher_weights) = fitting.fit(data, commands, panel.TASKS[family], law, horizon,
                                                                   fitting.COMPACT, representation=kind)
                policies = ((TERMINAL, weights), (TEACHER, teacher_weights))
            else:
                features, weights, _ = fitting.fit_terminal(data, commands, horizon, fitting.COMPACT, representation=kind)
                policies = ((TERMINAL, weights),)
            for evidence, weights in policies:
                actor = fitting.Policy(features, weights, commands, reference.fallback)
                route = binding.ReferenceRoute(actor, reference, lambda state: state[0] != features.readings.unknown)
                policy = binding.fitted.DeadlineController(route)

                def outcomes(trials, _capability):
                    return tuple(raw for _, raw in trials.gather(policy, ASSESS, 'assessment'))

                measured, assessment_charge = protected(panel, family, law, f'{seed}:assessment', ASSESS, outcomes)
                assessment_hash = sha256(json.dumps(measured, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                rows.append(dict(family=family, law=law, draw=draw, assignment=actor_name, representation=representation_name,
                                 evidence=evidence, refused=False, fit_charge=fit_charge, assessment_charge=assessment_charge,
                                 raw_losses=sum(raw < floor for raw in measured), gain=(mean(measured)-floor)/scale,
                                 assessment_sha256=assessment_hash, **diagnostics))
    return rows


def cases(first, draws):
    for panel, families in ((disclosed, (*disclosed.NOMINATIONS, disclosed.REFUSAL)),
                            (controls, (controls.tasks.TOMOGRAPHY, controls.tasks.VANE)),
                            (recent, (*recent.NOMINATIONS, recent.REFUSAL))):
        for family in families:
            laws = panel.regimes(family) if not panel.FAMILIES[family].qualified else ('stationary', 'observation')
            for law, draw in product(laws, range(first, first+draws)):
                yield panel.__name__, (family, law, draw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=len(DRAWS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(args.first_draw, args.draws)) for row in group])
