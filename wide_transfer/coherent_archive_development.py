"""Explore reuse of rewarded whole-reset plans across observed start contexts."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import coherent_discovery_development as pilot
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


class Archive(pilot.AssignedOnVisit):
    def __init__(self, commands, fallback, seed, reused):
        super().__init__(commands, fallback, seed, pilot.PHASED)
        self.archive = {}
        self.tried = defaultdict(set)
        self.reused = reused
        self.fitting = True

    def transpositions(self, saved):
        yield from ((None, pair) for pair in combinations(self.commands, 2))
        for token in sorted({token for token, _ in saved}):
            first, second = (saved.get((token, phase)) for phase in (0, 1))
            if first is not None and second is not None and first != second:
                yield token, tuple(sorted((first, second)))

    def nominate(self):
        if not self.archive:
            return {}
        ranked = sorted(self.archive, key=lambda key: (-self.archive[key][0], key))
        if self.initial in self.archive:
            ranked.remove(self.initial)
            ranked.insert(0, self.initial)
        if not self.fitting or (self.initial in self.archive and self.archive[self.initial][0] >= .98):
            return self.archive[ranked[0]][1]
        if not self.reused:
            return {}
        for origin in ranked:
            _, saved = self.archive[origin]
            rules = tuple(sorted(saved.items()))
            if origin != self.initial and (rules, None) not in self.tried[self.initial]:
                self.tried[self.initial].add((rules, None))
                return saved
            for token, pair in self.transpositions(saved):
                identity = rules, (token, pair)
                if identity in self.tried[self.initial]:
                    continue
                self.tried[self.initial].add(identity)
                first, second = pair
                swap = {first:second, second:first}
                return {key:swap.get(action, action) if token is None or key[0] == token else action
                        for key, action in saved.items()}
        return {}

    def start(self, reading):
        self.initial = reading[0]
        key = super().start(reading)
        self.plan = self.nominate()
        return key

    def action(self, key, _remaining, abort=False):
        if abort:
            return self.fallback
        if key not in self.assignment:
            if key in self.plan:
                self.assignment[key] = self.plan[key]
            elif self.fitting:
                self.assignment[key] = self.rng.choice(self.commands)
            else:
                self.assignment[key] = self.commands[0]
        return self.assignment[key]

    def update(self, gain):
        previous = self.archive.get(self.initial)
        if gain > 0 and (previous is None or gain > previous[0]):
            self.archive[self.initial] = gain, self.assignment.copy()


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-rewarded-plan-archive:{family}:{draw}'
    data = []
    for reused in (False, True):
        # Use the identical fit and assessment reset streams in both modes.
        scores = Counter()
        gains = []
        for name, n in (('fit', 112), ('assess', 64)):
            world = scope.Episodes(family, law, 0, f'{seed}:{name}')
            try:
                cap, b = world.pressure_capability(), world.baseline
                fallback = world.interface.fallback
                commands = tuple(sorted(set(cap.allowed_commands)-{fallback}))
                if name == 'fit':
                    policy = Archive(commands, fallback, f'{seed}:log', reused)
                policy.fitting = name == 'fit'
                controller = DeadlineController(policy)
                reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
                width = scope.panel.ceiling(family, law)-b
                with patch.object(world, 'discovery_scope', True):
                    for _ in range(n):
                        _, raw, _, valid = authenticated_reset(world, reader, controller,
                                                               cap.catalogue.ordinary, b, lambda _:world.raw)
                        if not valid or raw < b:
                            raise ValueError('the pilot must maintain its independently checked reset scope')
                        gain = (raw-b)/width
                        if policy.fitting:
                            scores['positive'] += gain > 0
                            policy.update(gain)
                        else:
                            gains.append(gain)
            finally:
                world.close()
        data.append(dict(family=family, law=law, draw=draw, reused=reused, raw_gain=mean(gains),
                         positive_fit=scores['positive'], context_policies=len(policy.archive)))
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    jobs = [identity for family, nomination in scope.panel.NOMINATIONS.items()
            for identity in product((family,), ('stationary', nomination), range(1989510, 1989530))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = [row for comparison in pool.map(case, jobs) for row in comparison]
    write_csv(args.output, data)
