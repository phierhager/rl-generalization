"""Use a small protected constant-policy screen before a costly structural fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer import checked_pressure_memory_service as service
from wide_transfer import verify_pressure_memory_transfer as disclosed
from wide_transfer.envelope_learner import DeadlineController


TAG = 'checked_constant_policy'
NAMESPACE = 'disclosed-simple-policy-opportunity'
FAMILIES = disclosed.STORAGE, disclosed.RANK, disclosed.disclosed.ALLOCATION, disclosed.disclosed.BEACON
SCREEN, CHECK = 2, 4
SCREEN_GAIN, CHECK_GAIN = .75, .85
BASE_COLLECT, BASE_RESTORE = service.collect, service.cadence_service.restore


class Constant:
    representation = Representation()
    guards, table = {}, {}

    def __init__(self, command, fallback):
        self.command, self.fallback = command, fallback

    def action(self, _context, _remaining, abort=False):
        return self.fallback if abort else self.command

    def contradiction(self, _context, _command, _result):
        return False


def rules_for(command):
    return (((TAG, True, command), ()),)


def restore(reference, horizon, rules, *, evidence=False):
    (tag, _, command), _ = rules[0]
    if tag == TAG:
        return DeadlineController(Constant(command, reference.fallback))
    return BASE_RESTORE(reference, horizon, rules, evidence=evidence)


def screen(trials, reference, cap, archived_command):
    commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
    reserve = service.learner.prior.boundary.PASSIVE + service.learner.prior.boundary.RANDOM + 12
    if trials.available() < len(commands) * SCREEN + CHECK + reserve:
        return ()
    shortlist = []
    for command in commands:
        actor = DeadlineController(Constant(command, reference.fallback))
        values = trials.gather(actor, SCREEN, 'constant_screen')
        if len(values) != SCREEN:
            return ()
        observed = min(raw for _, raw in values) - trials.floor
        if observed >= SCREEN_GAIN * (1. - trials.floor):
            shortlist.append((observed, command == archived_command, command))
    if not shortlist:
        return ()
    _, _, best = max(shortlist)
    actor = DeadlineController(Constant(best, reference.fallback))
    values = trials.gather(actor, CHECK, 'constant_return_check')
    gain = mean(raw for _, raw in values) - trials.floor if len(values) == CHECK else 0.
    return rules_for(best) if gain >= CHECK_GAIN * (1. - trials.floor) else ()


def collect(trials, reference, cap, seed, archive, *, use_signal, window_counts):
    if archive and archive[0][0][0][0] != TAG:
        return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal, window_counts=window_counts)
    previous = archive[0][0][0][2] if archive else None
    proposed = screen(trials, reference, cap, previous)
    if proposed or not trials.clean:
        return proposed, 'constant_candidate' if proposed else 'unverified_constant'
    return BASE_COLLECT(trials, reference, cap, seed, None, use_signal=use_signal, window_counts=window_counts)


def evaluate(identity, *, enable, namespace=NAMESPACE, design=None):
    design = design or disclosed.panel(identity[0])
    if not enable:
        return service.evaluate(design, identity, service.PRIMARY, namespace)
    routes = (*service.learner.prior.DECLARED_ROUTES, TAG)
    with (patch.object(service, 'collect', collect), patch.object(service.cadence_service, 'restore', restore),
          patch.object(service.learner.prior, 'DECLARED_ROUTES', routes)):
        return service.evaluate(design, identity, service.PRIMARY, namespace)


def summarize(identity, arm, result):
    trace, = result['arms'].values()
    approved = [trial for trial in trace['trials'] if trial['approval'] and trial['route'] == TAG]
    return dict(service.learner.window.previous.summarize(identity, arm, result), releases=len(approved),
                repairs=sum(trial['start'] >= result['switch'] for trial in approved))


def compare(identity):
    return [summarize(identity, arm, evaluate(identity, enable=enable))
            for arm, enable in (('frozen_structure', False), ('checked_simple_screen', True))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', required=True, type=int)
    parser.add_argument('--draws', default=6, type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(FAMILIES, disclosed.preceding.regimes(disclosed.STORAGE),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])


if __name__ == '__main__':
    main()
