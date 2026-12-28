"""Engineering check of matched reset-level assignments in disclosed tasks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.nonrepeating_transition_credit import Nonrepeating
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


PHASED = 'by_token_and_revisit_parity'
TOKEN = 'by_token'
STEP = 'nonrepeating'
MODES = STEP, TOKEN, PHASED
RESETS = 112
DRAWS = range(1989210, 1989226)


class AssignedOnVisit:
    guards, table = {}, {}

    def __init__(self, commands, fallback, seed, mode):
        self.commands, self.fallback, self.mode = commands, fallback, mode
        self.rng, self.representation = Random(seed), self

    def start(self, reading):
        self.visits = Counter()
        self.assignment = {}
        return self.advance(None, None, reading)

    def advance(self, _, _action, reading):
        token = reading[0]
        phase = self.visits[token] % 2 if self.mode == PHASED else 0
        self.visits[token] += 1
        return token, phase

    def action(self, key, _remaining, abort=False):
        if abort:
            return self.fallback
        if key not in self.assignment:
            self.assignment[key] = self.rng.choice(self.commands)
        return self.assignment[key]


class FittedPolicy(AssignedOnVisit):
    def __init__(self, commands, fallback, scores):
        super().__init__(commands, fallback, 0, PHASED)
        self.scores = scores

    def start(self, reading):
        self.initial = reading[0]
        return super().start(reading)

    def action(self, key, _remaining, abort=False):
        if abort:
            return self.fallback
        votes = self.scores.get((self.initial, key)) or self.scores.get((None, key))
        return max(self.commands, key=votes.__getitem__) if votes else self.commands[0]


def candidate(identity):
    family, law, draw = identity
    seed = f'disclosed-coherent-discovery-fit:{family}:{draw}'
    scores = defaultdict(Counter)
    outcomes = []
    for phase, trials in (('fit', RESETS), ('fresh', 64)):
        world = scope.Episodes(family, law, 0, f'{seed}:{phase}')
        try:
            cap = world.pressure_capability()
            fallback = world.interface.fallback
            allowed = tuple(sorted(set(cap.allowed_commands)-{fallback}))
            width = scope.panel.ceiling(family, law)-world.baseline
            if phase == 'fit':
                policy = AssignedOnVisit(allowed, fallback, seed, PHASED)
            else:
                policy = FittedPolicy(allowed, fallback, scores)
            actor = DeadlineController(policy)
            reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            with patch.object(world, 'discovery_scope', True):
                for _ in range(trials):
                    trial, raw, _, valid = authenticated_reset(world, reader, actor, cap.catalogue.ordinary,
                                                               world.baseline, lambda _:world.raw)
                    if not valid or raw < world.baseline:
                        raise ValueError('candidate development reset breached the fitting scope')
                    gain = (raw-world.baseline)/width
                    if phase == 'fresh':
                        outcomes.append(gain)
                    elif gain > 0.:
                        initial = trial.observation[0]
                        for key, action in policy.assignment.items():
                            # The action assigned on first visit was randomized at the level of this key.
                            scores[initial, key][action] += gain
                            scores[None, key][action] += gain
        finally:
            world.close()
    return dict(family=family, law=law, draw=draw, fresh=len(outcomes), raw_gain=mean(outcomes),
                positive=sum(gain > 0. for gain in outcomes))


def compare(identity):
    family, law, draw, mode = identity
    seed = f'disclosed-coherent-assignment-engineering:{family}:{draw}'
    world = scope.Episodes(family, law, 0, seed)
    try:
        cap = world.pressure_capability()
        fallback = world.interface.fallback
        allowed = tuple(sorted(set(cap.allowed_commands)-{fallback}))
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        if mode == STEP:
            policy = Nonrepeating(allowed, fallback, f'{seed}:policy')
        else:
            policy = AssignedOnVisit(allowed, fallback, f'{seed}:policy', mode)
        controller = DeadlineController(policy)
        floor, width = world.baseline, scope.panel.ceiling(family, law)-world.baseline
        outcomes = []
        with patch.object(world, 'discovery_scope', True):
            for _ in range(RESETS):
                _, raw, _, valid = authenticated_reset(world, reader, controller, cap.catalogue.ordinary,
                                                       floor, lambda _:world.raw)
                if not valid or raw < floor:
                    raise ValueError('a development reset breached the assigned scope')
                outcomes.append((raw-floor)/width)
        return dict(family=family, law=law, draw=draw, mode=mode, resets=len(outcomes),
                    positive=sum(gain > 0. for gain in outcomes), mean_gain=mean(outcomes),
                    charged=world.spent)
    finally:
        world.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.fit:
        sampling = product((scope.panel.RELAY,), ('stationary', 'dynamics'), range(1989310, 1989330))
    else:
        sampling = [identity for family, nomination in scope.panel.NOMINATIONS.items()
                    for identity in product((family,), ('stationary', nomination), DRAWS, MODES)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, list(pool.map(candidate if args.fit else compare, sampling)))
