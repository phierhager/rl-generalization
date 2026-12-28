"""Measure whether retreat on unrepresented readings causes avoidable gain losses."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
from itertools import product

from confirmatory.study import write_csv
from wide_transfer import checked_representation_teacher_capacity_development as prior
from wide_transfer import repeated_history_assignment_development as exploration


ARMS = ('terminal_original', 'terminal_wider', 'terminal_local',
        'witness_global', 'witness_local', 'witness_full')
CASES = prior.CASES
PILOT = range(2314520, 2314524)


class Guard:
    guards, table = {}, {}

    def __init__(self, actor, reference, known, local):
        self.actor, self.reference, self.known, self.local = actor, reference, known, local
        self.fallback, self.representation = reference.fallback, self

    def observed(self, reading):
        return prior.model.unwrap(reading) in self.known

    def start(self, observation):
        return (self.actor.representation.start(observation), self.reference.representation.start(observation),
                self.observed(observation))

    def advance(self, state, command, observation):
        candidate, reference, _ = state
        return (self.actor.representation.advance(candidate, command, observation),
                self.reference.representation.advance(reference, command, observation), self.observed(observation))

    def action(self, state, remaining, abort=False):
        candidate, reference, supported = state
        if abort:
            return self.fallback
        if supported:
            return self.actor.action(candidate, remaining)
        return self.reference.action(reference, remaining) if self.local else self.fallback

    def contradiction(self, _state, _command, _outcome):
        return False


def compare(case):
    family, law, draw = case
    seed = f'disclosed-local-protected-guard:{family}:{law}:{draw}'
    panel = prior.panel

    def scout(_, choices, fallback):
        return exploration.Repeated(choices, fallback, f'{seed}:scout')

    (source, commands, horizon), fit_charge = prior.collect(family, law, f'{seed}:source', prior.FIT, scout)
    floor = panel.FAMILIES[family].baseline
    span = panel.ceiling(family, law) - floor
    fitted = {size: prior.capacity(source, commands, panel.TASKS[family], law, horizon, size, labels=False)
              for size in (prior.ORIGINAL, prior.WIDER)}
    records = []
    for arm in ARMS:
        size = prior.ORIGINAL if arm == ARMS[0] else prior.WIDER
        features, weights = fitted[size]

        def actor(world, _commands, fallback):
            reference = panel.reference(world)
            witness = panel.template.witness(world, law)
            if arm == ARMS[-1]:
                return witness
            policy = (prior.live.CheckedPolicy(features, weights, commands, fallback, prior.model.HISTORY)
                      if arm.startswith('terminal_') else witness)
            local = arm in (ARMS[2], ARMS[4])
            return Guard(policy, reference, features.labels, local)

        (assessed, _, _), charge = prior.collect(family, law, f'{seed}:assessment', prior.TEST, actor)
        records.append(prior.summarize(family, law, draw, arm, assessed, charge, fit_charge, floor, span, horizon,
                                       None if arm == ARMS[-1] else len(features.labels)))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    roster = ((family, law, draw) for (family, law), draw in product(CASES, PILOT))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, roster) for row in group])
