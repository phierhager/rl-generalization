"""Compare uniform probing and dense sensing for the same terminal reward fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_serial_readout_development as serial
from wide_transfer import live_inventory_scope_transfer_external as earlier
from wide_transfer import live_serial_readout_development as live
from wide_transfer import live_serial_readout_transfer_external as later
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-directed-serial-evidence'
RESERVED, DRAWS = 2328599, range(2328600, 2328616)
SCOUT, FIT, SCREEN, ASSESS = 16, 24, 8, 24
MIN_HALF_LIFT, MIN_MEAN_LIFT = .05, .10
ARMS = 'randomized_sensing', 'directed_sensing'
FREQUENCY, CORRELATION = later.tasks.OSCILLATOR, earlier.tasks.CORRELATION
UNINFORMATIVE = 'decision_independent'
CASES = (
    *((FREQUENCY, law) for law in (*later.REGIMES, UNINFORMATIVE)),
    *((CORRELATION, law) for law in earlier.REGIMES),
    *((family, law) for family, law in later.NOMINATIONS.items() if family != FREQUENCY),
)


class IndependentDecisions(later.tasks.FrequencySwitching):
    """Preserve the report process and draw the payoff label independently."""

    def initialize(self):
        super().initialize()
        source = Random()
        source.setstate(self.rng.getstate())
        self.targets = [source.getrandbits(1) for _ in self.modes]

    def update(self, command, regime, active):
        lot, time = divmod(self.age, self.period)
        if time == self.deadlines[lot]:
            grade = self.events[self.age][2]
            credit = self.credit + grade * (command == self.labels[self.targets[lot]])
            super().update(command, regime, active)
            self.credit = credit
        else:
            super().update(command, regime, active)


class Directed(serial.Actor):
    def __init__(self, layout, fallback, commands, seed):
        super().__init__(layout, fallback, 'constant', (KEEP,) * serial.WIDTH)
        self.random, self.commands = Random(seed), commands

    def action(self, state, remaining, abort=False):
        if not abort and state[0] in self.readout.decisions:
            return self.random.choice(self.commands)
        return super().action(state, remaining, abort)


def public_episodes(panel, family, law, switch, seed):
    if law == UNINFORMATIVE:
        with patch.object(later, 'TASKS', {**later.TASKS, family: IndependentDecisions}):
            return later.Episodes(family, 'stationary', switch, seed)
    return panel.Episodes(family, law, switch, seed)


def collect(panel, family, law, seed, count, factory):
    # Fitting sees the stated payoff range. Oracle ceilings are scorer inputs only.
    device = SimpleNamespace(Episodes=lambda *args: public_episodes(panel, *args), ceiling=lambda *_: 1.)
    result, commands, charged, failed = serial.evidence.gather(device, family, law, seed, count, factory)
    if len(result) != count or failed:
        raise ValueError('the protected fit or assessment left its declared evidence scope')
    histories = [(tuple(map(serial.unwrap, observed)), actions, value) for observed, actions, value in result]
    return histories, commands, charged


def learn(histories, commands, layout):
    folds = tuple(serial.batches(histories[index::2], layout.reset) for index in range(2))
    if any(not fold or any(not serial.allowed_lot(words, layout) for lots, _ in fold for words, _ in lots)
           for fold in folds):
        return None, None, dict(fit_shape=False)
    complete = tuple(row for fold in folds for row in fold)
    baseline = serial.fit(complete, layout, commands, 'constant')[0]
    evidence = [[live.dependence(fold, layout, parity) for fold in folds] for parity in range(2)]
    parity = max(range(2), key=lambda index: min(score for _, score in evidence[index]))
    support = min(count for count, _ in evidence[parity])
    dependence = min(score for _, score in evidence[parity])
    metrics = dict(fit_shape=True, sign_pairs=support, dependence=dependence)
    if dependence < live.MIN_COVARIANCE:
        return baseline, None, metrics
    feature = 'odd_gap' if parity else 'even_gap'
    labels, exposures, _, _ = serial.fit(complete, layout, commands, feature)
    if labels[0] == labels[2] or min(exposures[0], exposures[2]) < 1.:
        return baseline, None, metrics
    return baseline, (feature, labels), metrics


def compare(identity):
    (family, law), draw = identity
    panel = earlier if family == CORRELATION else later
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'

    def gather(stage, count, factory):
        return collect(panel, family, law, f'{seed}:{stage}', count, factory)

    def uniform(commands, fallback):
        return serial.evidence.Uniform(commands, fallback, f'{seed}:random-actions')

    raw, commands, scout_charge = gather('scout', SCOUT, uniform)
    layout = serial.infer(raw[:SCOUT // 2], commands)
    checked = layout and serial.checked_layout(serial.batches(raw[SCOUT // 2:], layout.reset), layout, commands)
    common = dict(family=family, law=law, draw=draw, scout_charge=scout_charge,
                  layout=bool(checked and checked >= serial.MIN_PROBE_ADVANTAGE))
    if not common['layout']:
        return [dict(common, arm=arm, selected=False, final=0., fit_charge=0, screen_charge=0) for arm in ARMS]

    def directed(allowed, fallback):
        return Directed(layout, fallback, allowed, f'{seed}:decision-randomization')

    def factory(rule):
        return lambda _, fallback: serial.Actor(layout, fallback, *rule)

    values = []
    for arm, logging in zip(ARMS, (uniform, directed), strict=True):
        logs, previous, fit_charge = gather('fit', FIT, logging)
        if previous != commands:
            raise ValueError('the protected action menu changed during this fixed-law fit')
        labels, candidate, notes = learn(logs, commands, layout)
        if labels is None:
            values.append(dict(common, **notes, arm=arm, selected=False, final=0., fit_charge=fit_charge,
                               screen_charge=0))
            continue
        constant = 'constant', labels
        option = candidate if candidate is not None else constant
        screens = [gather(f'screen-{index}', SCREEN, factory(rule))
                   for index, rule in enumerate((constant, option))]
        direct = [[record[-1] for record in outcome[0]] for outcome in screens]
        lift = [new - old for old, new in zip(*direct, strict=True)]
        selected = candidate is not None and mean(lift) >= MIN_MEAN_LIFT and all(
            mean(lift[index::2]) >= MIN_HALF_LIFT for index in (0, 1))

        def score(rule):
            result, _, cost = gather('assessment', ASSESS, factory(rule))
            baseline = panel.FAMILIES[family].baseline
            ceiling = panel.ceiling(family, 'stationary' if law == UNINFORMATIVE else law)
            return mean(row[-1] for row in result) * (1. - baseline) / (ceiling - baseline), cost

        base, assess_charge = score(constant)
        fitted, charge = score(option) if candidate else (base, 0)
        values.append(dict(common, **notes, arm=arm, selected=selected, eligible=candidate is not None,
                           representation=option[0], candidate_gain=fitted, constant_gain=base,
                           final=fitted if selected else base, screen_lift=mean(lift), fit_charge=fit_charge,
                           screen_charge=sum(result[2] for result in screens), assessment_charge=assess_charge + charge))
    if all(row.get('fit_shape', False) for row in values) and any(
            values[0][key] != values[1][key] for key in ('fit_charge', 'screen_charge')):
        raise ValueError('matched fitting and screening budgets must have the same interaction cost')
    return values


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = product(CASES, (RESERVED,) if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for grouped in pool.map(compare, identities) for row in grouped])
