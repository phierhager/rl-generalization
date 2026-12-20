"""Compare policy-return screening with log prediction at matched protected spend."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_serial_readout_development as serial
from wide_transfer import live_inventory_scope_transfer_external as original


CORRELATION = original.tasks.CORRELATION
LAWS = tuple(original.REGIMES) + ('uninformative',)
RESERVED, DRAWS = 2323399, range(2323400, 2323416)
PAIRS = 4
MIN_PAIR_LIFT, MIN_MEAN_LIFT = .12, .20
METHODS = 'logged_return_selection', 'protected_candidate_screen'


class IndependentReports(original.tasks.CensoredCorrelation):
    """Retain the report channel and make the hidden mode independent of every sign."""

    def initialize(self):
        super().initialize()
        self.shocks = [(0. if flip < .5 else 1., missing, grade) for flip, missing, grade in self.shocks]


class UninformativePanel:
    ceiling = staticmethod(original.ceiling)

    @staticmethod
    def Episodes(family, _law, switch, seed):
        with patch.object(original, 'TASKS', {CORRELATION: IndependentReports}):
            return original.Episodes(family, 'stationary', switch, seed)


def data(panel, law, seed, count, actor):
    rows, actions, charged, failed = serial.evidence.gather(panel, CORRELATION, law, seed, count, actor)
    if failed or len(rows) != count:
        raise ValueError('every development comparison must stay in its authenticated ordinary scope')
    return rows, actions, charged


def draw_actions(panel, law, seed, count):
    return data(panel, law, seed, count,
                lambda commands, fallback: serial.evidence.Uniform(commands, fallback, f'{seed}:commands'))


def outcomes(panel, law, seed, count, readout, arm, labels):
    rows, _, charged = data(panel, law, seed, count,
                            lambda _, fallback: serial.Actor(readout, fallback, arm, labels))
    return [row[-1] for row in rows], charged


def logged_selection(terminal, holdout, readout, commands, models):
    losses = {arm: serial.validation_loss(holdout, readout, commands, arm, model) for arm, model in models.items()}
    skills = {arm: 1. - loss / max(losses['constant'], 1.e-12) for arm, loss in losses.items()}
    eligible = []
    for arm in serial.ARMS[1:]:
        labels = models[arm][0]
        first, left, _, _ = serial.fit(terminal[:serial.FIT // 2], readout, commands, arm)
        second, right, _, _ = serial.fit(terminal[serial.FIT // 2:], readout, commands, arm)
        if (skills[arm] >= serial.MIN_RETURN_SKILL and labels[0] != labels[2]
                and all(first[i] == second[i] == labels[i] and min(left[i], right[i]) >= 1. for i in (0, 2))):
            eligible.append(arm)
    return (max(eligible, key=skills.__getitem__) if eligible else None), skills


def protected_selection(panel, law, seed, readout, models):
    return_width = original.ceiling(CORRELATION, law) - original.FAMILIES[CORRELATION].baseline
    # The paired simulator resets share independent lot draws for the same seed.
    # Report columns use oracle shares. The screen compares absolute paid return differences.
    returns = {arm: outcomes(panel, law, seed, PAIRS, readout, arm, model[0]) for arm, model in models.items()}
    reference = returns['constant'][0]
    lift = {arm: [return_width * (candidate - official) for candidate, official in zip(result, reference, strict=True)]
            for arm, (result, _) in returns.items()}
    eligible = [arm for arm in serial.ARMS[1:] if min(lift[arm]) >= MIN_PAIR_LIFT and mean(lift[arm]) >= MIN_MEAN_LIFT]
    chosen = max(eligible, key=lambda arm: mean(lift[arm])) if eligible else None
    return chosen, lift, sum(charge for _, charge in returns.values())


def measure(identity):
    law, draw = identity
    panel = UninformativePanel if law == 'uninformative' else original
    seed = f'disclosed-serial-candidate-screen:{law}:{draw}'
    shared, commands, cost = draw_actions(panel, law, f'{seed}:shared', serial.DISCOVER + serial.CHECK + serial.FIT)
    source = dict(law=law, draw=draw, fit_charge=cost)
    readout = serial.infer(shared[:serial.DISCOVER], commands)
    if readout is None:
        return [dict(source, method=method, candidate=None, gain=0., validated=False) for method in METHODS]
    check = serial.batches(shared[serial.DISCOVER:-serial.FIT], readout.reset)
    terminal = serial.batches(shared[-serial.FIT:], readout.reset)
    advantage = min(serial.checked_layout(fold, readout, commands) for fold in (check, terminal))
    source.update(period=readout.period, probe_lift=advantage)
    if advantage < serial.MIN_PROBE_ADVANTAGE:
        return [dict(source, method=method, candidate=None, gain=0., validated=False) for method in METHODS]
    logs, matched_commands, log_charge = draw_actions(panel, law, f'{seed}:validation', serial.VALIDATE)
    if matched_commands != commands:
        raise ValueError('the shared action scope changed during validation')
    holdout = serial.batches(logs, readout.reset)
    models = {arm: serial.fit(terminal, readout, commands, arm) for arm in serial.ARMS}
    logged, skills = logged_selection(terminal, holdout, readout, commands, models)
    selected, lifts, direct_charge = protected_selection(panel, law, f'{seed}:screen', readout, models)
    if direct_charge != log_charge:
        raise ValueError('complete matched validation budgets must incur the same charge')
    outputs = []
    for method, choice in zip(METHODS, (logged, selected), strict=True):
        gain, assessed = 0., 0
        if choice is not None:
            result, assessed = outcomes(panel, law, f'{seed}:independent', serial.ASSESS, readout, choice, models[choice][0])
            gain = mean(result)
        outputs.append(dict(source, method=method, candidate=choice, gain=gain, validated=True,
                            validation_charge=log_charge, assessment_charge=assessed, odd_prediction_skill=skills['odd_gap'],
                            odd_screen_min=min(lifts['odd_gap']), odd_screen_mean=mean(lifts['odd_gap']),
                            constant_command=models['constant'][0][1],
                            selected_low=models[choice][0][0] if choice else None,
                            selected_high=models[choice][0][2] if choice else None))
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = [row for rows in pool.map(measure, product(LAWS, draws)) for row in rows]
    write_csv(args.output, results)
