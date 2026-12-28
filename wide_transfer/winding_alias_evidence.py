"""Stress a circular-motion certificate with observationally hidden full turns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import expm1, log1p
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion as motion
from wide_transfer import cyclic_motion_development as development
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_cue_transfer_external_panel as panel
from wide_transfer import public_targeted_role_external as design
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_targeted_role_external_tasks import Winding
from wide_transfer.scope_monitor_tasks import FAST, KEEP


RATE, SEVERITY, RESETS = .01, .22, 64
RATES = (0., .0025, .005, RATE, .02, .05, 1.)


class WholeTurnAlias(Winding):
    """An unmeasured complete turn causes wear when the clutch is closed."""

    def __init__(self, seed, law, rate):
        super().__init__(seed, law)
        self.extra = Random(f'{seed}:unobserved-complete-turns')
        self.rate = rate

    def initialize(self):
        super().initialize()
        self.hidden_turns, self.damaged = 0, False

    def update(self, command, regime, active):
        _, time = divmod(self.age, self.period)
        if time == 0:
            self.hidden_turns = 0
        if time == 0 or not self.sealed:
            if command in DRIVE and self.extra.random() < self.rate:
                self.hidden_turns += 1
            if command == FAST and self.hidden_turns:
                self.damaged = True
        super().update(command, regime, active)

    def quality(self, regime, active):
        return -SEVERITY if self.damaged else super().quality(regime, active)


def execute(process, law, actor):
    first = process.reset(law, True, (0., 0.), (False, False))
    words, actions = [first], []
    state = actor.representation.start(first)
    active_steps, committed = 0, 0
    for time in range(process.horizon - 1):
        _, tick = divmod(time, process.period)
        if tick == 0:
            active_steps = 0
        command = actor.action(state, process.horizon - 1 - time)
        if tick == 0 or not process.sealed:
            if command in DRIVE:
                active_steps += 1
            elif command == FAST:
                committed += active_steps
        word, payout, done = process.step(command, law, True)
        state = actor.representation.advance(state, command, word)
        words.append(word)
        actions.append(command)
    if not done:
        raise ValueError('a fixed-law study requires a complete terminal observation')
    return tuple(words), tuple(actions), payout, committed


def run_case(identity):
    law, draw = identity
    family, seed = design.tasks.WINDING, f'disclosed-whole-turn-evidence:{draw}'
    calendar, chart, cost = development.survey(design, family, law, seed, True)
    planned, _ = development.select(design, family, law, seed, calendar, chart, cost, 'lifted')
    if not planned:
        raise ValueError('the stress study requires a fitted ordinary winding policy')
    reference = panel.Reference(panel.PublicPolicy(Winding, None), panel.unwrap)
    candidate = motion.restore(reference, Winding.horizon, planned, evidence=False)
    rows = []
    for reset in range(RESETS):
        key = f'{seed}:matched-reset:{reset}'
        nominal = execute(Winding(key, law), law, candidate)
        hidden = execute(WholeTurnAlias(key, law, RATE), law, candidate)
        forced = execute(WholeTurnAlias(key, law, 1.), law, candidate)
        if nominal[:2] != hidden[:2] or nominal[:2] != forced[:2] or nominal[3] != hidden[3] or nominal[3] != forced[3]:
            raise ValueError('the added turns must leave actions and wrapped observations unchanged')
        if (forced[2] < Winding.baseline) != bool(nominal[3]):
            raise ValueError('each committed drive can trigger an undetected loss')
        ordinary_log = execute(Winding(key, law), law, reference)
        alias_log = execute(WholeTurnAlias(key, law, 1.), law, reference)
        if ordinary_log != alias_log or ordinary_log[2] != Winding.baseline:
            raise ValueError('reference logs must have identical histories and terminal payouts')

        def continued():
            return discovery.base.exploration.Uniform((KEEP, *DRIVE), fallback=KEEP, seed=f'{key}:continued')

        continued_log = execute(Winding(key, law), law, continued())
        alias_continued = execute(WholeTurnAlias(key, law, 1.), law, continued())
        if continued_log != alias_continued or continued_log[2] != Winding.baseline:
            raise ValueError('motion-only logs must have identical histories and terminal payouts')
        rows.append(dict(law=law, draw=draw, reset=reset, committed_drives=nominal[3],
                         clean_gain=(nominal[2] - Winding.baseline) / Winding.width,
                         continued_drives=sum(action in DRIVE for action in continued_log[1]),
                         sampled_harm=hidden[2] < Winding.baseline, forced_harm=forced[2] < Winding.baseline))
    return rows


def harm(rate, drives):
    return float(drives > 0) if rate == 1. else -expm1(drives * log1p(-rate))


def summarize(rows, rate):
    probabilities = [harm(rate, row['committed_drives']) for row in rows]
    scores = [(1. - risk) * row['clean_gain'] - risk * SEVERITY for row, risk in zip(rows, probabilities, strict=True)]
    result = dict(hidden_turn_rate=rate, trajectories=len(rows), conditional_harm=mean(probabilities),
                  unconditional_harm=.95 * mean(probabilities), offered_gain=.95 * mean(scores),
                  mean_drives=mean(row['committed_drives'] for row in rows), observed_harm=None)
    if rate == RATE:
        result['observed_harm'] = mean(row['sampled_harm'] for row in rows)
    if rate == 1.:
        result['observed_harm'] = mean(row['forced_harm'] for row in rows)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    roster = product(('stationary', 'observation'), range(2087840, 2087848))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trajectories = [row for batch in pool.map(run_case, roster) for row in batch]
    groups = {law: [row for row in trajectories if row['law'] == law] for law in ('stationary', 'observation')}
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'winding-whole-turn-risk.csv', [dict(law=law, **summarize(rows, rate))
                                                           for law, rows in groups.items() for rate in RATES])
    write_csv(args.output / 'winding-whole-turn-replays.csv', trajectories)
