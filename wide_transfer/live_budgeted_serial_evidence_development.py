"""Check the incumbent screen and try a short directed fit before expanding it."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_directed_serial_evidence_development as prior


NAMESPACE = 'disclosed-live-budgeted-serial-evidence'
RESERVED, DRAWS = 2328899, range(2328900, 2328908)
BASE, FULL, GATED, BUDGETED = ARMS = (prior.BASE, prior.DIRECTED, 'gated_directed_fit', 'short_first_directed_fit')
SHORT, TRIPLES = 8, 3
INCUMBENT_TARGET, SHORT_SCREEN = .80, .20
CASES = prior.CASES
evidence, serial, live = prior.evidence, prior.serial, prior.live
base_collect = prior.collect


def expand(trials, histories, layout, commands, reference, seed, count):
    logger = evidence.Directed(layout, reference.fallback, commands, f'{seed}:budgeted-serial-fit:{len(histories)}')
    raw = live.core.histories(trials.gather(live.core.DeadlineController(logger), count, 'budgeted_serial_reward_fit'))
    if len(raw) != count:
        return False
    histories.extend((tuple(map(serial.unwrap, words)), actions, reward) for words, actions, reward in raw)
    return True


def validate(trials, histories, layout, commands, reference, previous, seed, *, short):
    label, candidate, metrics = evidence.learn(histories, commands, layout)
    if candidate is None:
        return None, dict(metrics, eligible=False)
    complete = [live.core.DeadlineController(prior.serial_service.Candidate(layout, reference, *rule))
                for rule in (('constant', label), candidate)]
    actors = (previous, *complete)
    order = Random(f'{seed}:budgeted-serial-screen:{len(histories)}')
    lifts = []
    for _ in range(TRIPLES if short else evidence.SCREEN):
        assignments = [0, 1, 2]
        order.shuffle(assignments)
        returns = [0., 0., 0.]
        for index in assignments:
            receipt = trials.sample(actors[index], 'budgeted_serial_policy_screen')
            if receipt is None:
                return None, dict(metrics, eligible=True)
            returns[index] = receipt[1]
        lifts.append(tuple((returns[2] - competitor) / (1. - trials.floor) for competitor in returns[:2]))
    primary, constant = zip(*lifts, strict=True)
    margin = SHORT_SCREEN if short else evidence.MIN_MEAN_LIFT
    evidence_in_folds = (all(min(series) >= evidence.MIN_HALF_LIFT for series in (primary, constant)) if short else
                         all(mean(series[fold::2]) >= evidence.MIN_HALF_LIFT
                             for series in (primary, constant) for fold in (0, 1)))
    passed = min(mean(primary), mean(constant)) >= margin and evidence_in_folds
    return complete[-1] if passed else None, dict(metrics, eligible=True, screen_lift=mean(primary),
                                                 constant_lift=mean(constant))


class Attempt(live.Attempt):
    def __init__(self, *args, short_first, **kwargs):
        super().__init__(*args, **kwargs)
        self.short_first = short_first

    def propose(self, trials, reference, commands, seed):
        existing, preceding = prior.proposals.propose, len(self.events)
        tape = None

        def capture(data, allowed, baseline, horizon, floor, stream):
            nonlocal tape
            tape = data
            return existing(data, allowed, baseline, horizon, floor, stream)

        with patch.object(prior.proposals, 'propose', capture):
            rules, stage = super().propose(trials, reference, commands, seed)
        if not rules or tape is None or len(self.events) <= preceding or not trials.clean:
            return rules, stage
        event = self.events[-1]
        paid = dict(event.get('measured', ())).get(event['mode'])
        notes = dict(existing_gain=(paid - trials.floor) / (1. - trials.floor) if paid is not None else None)
        event['serial_reward_evidence'] = notes
        if paid is None or notes['existing_gain'] >= INCUMBENT_TARGET:
            notes['skipped_high_gain'] = paid is not None
            return rules, stage
        layout = prior.layout_from_tape(tape, commands)
        notes['layout'] = layout is not None
        if layout is None:
            return rules, stage
        incumbent = live.restore(None, reference, trials.span - 1, rules, evidence=True)
        history, start = [], trials.world.spent
        settings = (True, False) if self.short_first else (False,)
        for short in settings:
            count = (SHORT if short else evidence.FIT) - len(history)
            required = count + 3 * (TRIPLES if short else evidence.SCREEN)
            if trials.available() < required:
                continue
            if not expand(trials, history, layout, commands, reference, seed, count):
                return (), 'binding_scope_unverified'
            option, measured = validate(trials, history, layout, commands, reference, incumbent, seed, short=short)
            notes.update(measured, fitting_resets=len(history), charge=trials.world.spent - start)
            if not trials.clean:
                return (), 'binding_scope_unverified'
            if option is not None:
                upgraded = option.base.specification
                if self.pending is not None:
                    self.pending = upgraded, self.pending[1]
                event.update(directed_offer=True, directed_nomination=True)
                return upgraded, f'group_screen_{prior.serial_service.NAME}'
        return rules, stage


def collect(identity, arm):
    with patch.object(prior, 'NAMESPACE', NAMESPACE):
        if arm in (BASE, FULL):
            return base_collect(identity, arm)
        panel = evidence.earlier if identity[0] == evidence.CORRELATION else evidence.later
        with (patch.object(live, 'panel', panel), patch.object(prior.reserve, 'NAMESPACE', NAMESPACE),
              patch.object(live, 'Attempt', lambda *args, **kwargs: Attempt(*args, short_first=arm == BUDGETED, **kwargs))):
            return prior.reserve.collect(identity, prior.reserve.LEARNED)


def assess(identity):
    with patch.multiple(prior, ARMS=ARMS, collect=collect):
        return prior.compare(identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = product(CASES, (RESERVED,) if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(assess, identities) for row in group])
