"""Compare adaptive and fixed analyzer choices with supplied cue scopes in engineering."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import timed_readout_external_panel as task
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import REGIMES
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_tasks import FAST, KEEP
from wide_transfer.transport_learner import CheckedTrials


KEYS = tuple(product((0, 1), repeat=3))
COLUMNS = {key: index for index, key in enumerate(KEYS)}
FITTING_COUNTS = 12, 24, 64
ASSESSMENT_RESETS = 64
FIT_STREAMS = 4
READOUT = task.ConditionalInspection


class InspectionPolicy:
    guards, table = {}, {}

    def __init__(self, fallback, analyzer, commit):
        self.representation = self
        self.fallback = fallback
        self.analyzer, self.commit = analyzer, commit
        self.visits = []

    def start(self, observation):
        return observation[0], None, None, None

    def advance(self, context, action, observation):
        previous, key, analyzer, result = context
        cue = observation[0]
        if cue == READOUT.PROBE:
            key = analyzer = result = None
        if cue in (READOUT.KEY, READOUT.KEY+1):
            key = cue-READOUT.KEY
        if previous == READOUT.ANALYZE and action in DRIVE:
            analyzer = DRIVE.index(action)
        if cue in (READOUT.RESULT, READOUT.RESULT+1):
            result = cue-READOUT.RESULT
        return cue, key, analyzer, result

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        cue, key, analyzer, result = context
        if cue == READOUT.PROBE:
            return FAST
        if key is not None and cue == READOUT.ANALYZE:
            return DRIVE[int(self.analyzer(key))]
        if None not in (key, analyzer, result) and cue == READOUT.COMMIT:
            state = key, analyzer, result
            command = int(self.commit(state))
            self.visits.append((state, command))
            return DRIVE[command]
        return KEEP


def samples(law, seed, count, policy=None):
    world = task.Episodes(task.MEMORY_FAMILY, law, 0, f'adaptive-protected-engineering:{seed}')
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = world.pressure_capability().catalogue.ordinary
    chooser = Random(f'analyzer-engineering-randomization:{seed}')

    def randomize(_context):
        return chooser.getrandbits(1)

    if policy is None:
        select_analyzer = select_commitment = randomize
    else:
        analyzers, decisions = policy
        select_analyzer, select_commitment = analyzers.__getitem__, decisions.__getitem__
    records = []
    try:
        for _ in range(count):
            actor = InspectionPolicy(world.interface.fallback, select_analyzer, select_commitment)
            _, raw, _, verified = authenticated_reset(world, reader, DeadlineController(actor), ordinary, world.baseline,
                                                      lambda episode: task.raw_return(world, episode))
            if not verified or raw < world.baseline or len(actor.visits) != READOUT.lots:
                raise ValueError('this engineering comparison requires complete authenticated ordinary lots')
            records.append(((raw-world.baseline)/world.task.width, tuple(actor.visits)))
    finally:
        world.close()
    return records


def fit(records):
    design = np.zeros((len(records), len(KEYS)))
    for index, (_, visits) in enumerate(records):
        for key, command in visits:
            design[index, COLUMNS[key]] += 2*command-1
    returns = np.array([payoff for payoff, _ in records])
    centered = design-design.mean(axis=0)
    effects = np.linalg.solve(centered.T@centered+.5*np.eye(len(KEYS)), centered.T@(returns-returns.mean()))
    strengths = np.mean(abs(effects.reshape(2, 2, 2)), axis=-1)
    adaptive = tuple(strengths.argmax(axis=1))
    fixed = int(strengths.mean(axis=0).argmax())
    decisions = {key: int(effect >= 0.) for key, effect in zip(KEYS, effects, strict=True)}
    return (adaptive, decisions), ((fixed, fixed), decisions)


def report(output):
    results = []
    for law, index in product(REGIMES, range(FIT_STREAMS)):
        training = samples(law, f'{law}:fit:{index}', max(FITTING_COUNTS))
        for budget in FITTING_COUNTS:
            adaptive, fixed = fit(training[:budget])
            evaluation_seed = f'{law}:independent:{index}'
            gains = [mean(raw for raw, _ in samples(law, evaluation_seed, ASSESSMENT_RESETS, candidate))
                     for candidate in (adaptive, fixed)]
            results.append(dict(law=law, fitting_stream=index, fitting_resets=budget, assessment_resets=ASSESSMENT_RESETS,
                                adaptive_raw_gain=gains[0], fixed_raw_gain=gains[1]))
    write_csv(output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(parser.parse_args().output)
