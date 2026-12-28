"""Test short protected interventions when passive observations hide an action delay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_live_development as live
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform


REFERENCE, PRIMARY = ARMS = 'passive_delay_gate', 'short_protected_excitation_gate'
SCOUT_FIT, SCOUT_CALIBRATION, SCOUT_STEPS = 8, 4, 32
NAMESPACE = 'disclosed-short-excitation-for-delay'
feedback = live.feedback
disclosed, storage = feedback.disclosed, feedback.disclosed.tasks.BALANCE
BASE_RECONSIDER = live.reconsider


class QuietLaggedBalance(disclosed.tasks.LaggedBalance):
    def initialize(self):
        super().initialize()
        self.targets = (self.targets[0],) * len(self.targets)


class QuietEpisodes(disclosed.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.object(disclosed, 'TASKS', dict(disclosed.TASKS, **{storage: QuietLaggedBalance})):
            super().__init__(family, law, switch, seed)


class Scout(Uniform):
    def start(self, _observation):
        return 0

    def advance(self, age, _action, _observation):
        return age + 1

    def action(self, age, remaining, abort=False):
        return self.fallback if abort or age >= SCOUT_STEPS else super().action(age, remaining)


def compact(passive):
    return passive is not None and len({int(word) for path in passive[0] for word in path}) <= 32


def scout(trials, reference, capability, seed, counts):
    needed = SCOUT_FIT + SCOUT_CALIBRATION + live.FIT + live.CALIBRATION + live.SCREEN + live.slot.RESERVE
    if not trials.clean or trials.available() < needed:
        return False
    start = trials.world.spent
    counts['scouts'] += 1
    try:
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        actor = DeadlineController(Scout(commands, reference.fallback, f'{seed}:short-excitation'))
        observed = trials.gather(actor, SCOUT_FIT + SCOUT_CALIBRATION, 'short_delay_excitation')
        if len(observed) != SCOUT_FIT + SCOUT_CALIBRATION:
            return False
        data = [(*feedback.evidence.words_and_commands(trial), raw - trials.floor) for trial, raw in observed]
        fit, control = data[:SCOUT_FIT], data[SCOUT_FIT:]
        words = {word for path, _, _ in fit for word in path}
        if not 1 < len(words) <= 32:
            return False
        maps = [feedback.transition_map(feedback.transition_rows(fit, delay), 3) for delay in feedback.DELAYS]
        inspected = [feedback.predict_score(feedback.transition_rows(control, delay), model, len(words))
                     for delay, model in zip(feedback.DELAYS, maps, strict=True)]
        best, second = sorted(feedback.DELAYS, key=inspected.__getitem__, reverse=True)[:2]
        supported = (best > 0 and inspected[best][0] - inspected[second][0] >= live.MIN_PREDICTION_ADVANTAGE
                     and inspected[best][1] >= live.MIN_MODAL_ACCURACY)
        counts['supported'] += supported
        return supported
    finally:
        counts['scout_charge'] += trials.world.spent - start


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, excitation, **options):
    passive = captured.get(trials, {}).get('baseline')
    if archive is None and compact(passive) and not live.plausibly_dense(passive):
        if scout(trials, reference, capability, seed, excitation):
            start = trials.world.spent
            try:
                proposed = live.replay(trials, reference, capability, seed, stats)
                if proposed or not trials.clean:
                    return proposed, 'short_excitation_delay_candidate' if proposed else 'unverified_excitation'
            finally:
                stats['charge'] += trials.world.spent - start
    return BASE_RECONSIDER(trials, reference, capability, seed, archive, captured=captured, stats=stats, **options)


def compare(identity):
    family, law, draw, quiet = identity
    design = SimpleNamespace(**dict(vars(disclosed), Episodes=QuietEpisodes)) if quiet else feedback.PANELS[family]
    rows, shared = [], None
    for arm in ARMS:
        counts = dict(scouts=0, supported=0, scout_charge=0)
        handler = partial(reconsider, excitation=counts) if arm == PRIMARY else BASE_RECONSIDER
        with patch.object(live, 'reconsider', handler):
            result, stats = live.run(design, (family, law, draw), live.PRIMARY, NAMESPACE)
        outcome, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('use matching excitation experiments and checkpoints')
        shared = result
        fields = outcome['scores']
        rows.append(dict(family=family, law=law, draw=draw, quiet=quiet, arm=arm, **counts, **stats,
                         early=fields['early']['gain'], final=fields['final']['gain'], active=fields['final']['active'],
                         raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=8, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = ((family, law, draw, quiet)
             for (family, quiet), draw in product((*((family, False) for family in feedback.PANELS), (storage, True)),
                                                 range(args.first_draw, args.first_draw + args.draws))
             for law in feedback.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
