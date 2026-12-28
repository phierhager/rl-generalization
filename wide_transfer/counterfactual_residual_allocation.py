"""Compare protected policy residuals before allocating additional evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import protected_history_policy_refinement as study
from wide_transfer.panel import REGIMES


NAMESPACE = 'disclosed-counterfactual-residual-allocation'
MIN_EFFECT, PREFIX_RESETS = .05, 3
ORIGINAL_NOMINATE = study.nominate
model = study.model


def predicted_level(records, features, commands, weights, horizon):
    width = len(commands)
    indices = {command: index for index, command in enumerate(commands)}
    codes = np.eye(width) - 1. / width
    output = []
    for observations, pressed, _ in records:
        traces, level = features.zero, 0.
        for word, action in zip(observations[:len(pressed)], pressed, strict=True):
            reading = features.word(word)
            if action in indices:
                estimates = features.features(reading, traces, model.HISTORY) @ weights
                level += float(estimates @ codes[indices[action]])
            traces = features.update(traces, reading)
        output.append(level / horizon)
    return output


def screen(panel, identity, training, features, weights, commands, candidate):
    family, law, draw = identity
    horizon = panel.FAMILIES[family].horizon
    fitted = predicted_level(training, features, commands, weights, horizon)
    offset = mean(value for _, _, value in training) - mean(fitted)
    actual, predicted, spent = [], [], 0
    for index, replacement in enumerate((None, candidate)):
        records, observed, charge, scope = model.feedback.gather(
            panel, family, law, f'{NAMESPACE}:{family}:{draw}:contrast-prefix:{index}', PREFIX_RESETS,
            lambda _, fallback: study.LocalSubstitution(features, weights, commands, fallback, model.HISTORY, replacement))
        if scope or len(records) != PREFIX_RESETS or observed != commands:
            raise ValueError('collect the complete independent protected comparison')
        actual.append(mean(value for _, _, value in records))
        predicted.append(offset + mean(predicted_level(records, features, commands, weights, horizon)))
        spent += charge
    observed_lift, fitted_lift = actual[1] - actual[0], predicted[1] - predicted[0]
    return dict(observed_prefix_lift=observed_lift, fitted_prefix_lift=fitted_lift,
                residual_lift=observed_lift-fitted_lift, prefix_charge=spent, has_local_change=candidate is not None)


def evaluate(identity):
    family, law, draw = identity
    panel = study.prior.PANELS[family]
    evidence = {}

    def measured(data, features, weights, commands):
        choices = ORIGINAL_NOMINATE(data, features, weights, commands)
        first = choices[0] if choices else None
        evidence.update(screen(panel, identity, data, features, weights, commands, first))
        return choices

    with patch.multiple(study, NAMESPACE=NAMESPACE, nominate=measured):
        rows = {row['arm']: row for row in study.evaluate(identity)}
    terminal, direct = rows[study.TERMINAL], rows[study.DIRECT]
    if any(row['scope'] or row['gain'] is None for row in (terminal, direct)):
        raise ValueError('require both independent protected assessments')
    if terminal['fitting_charge'] != direct['fitting_charge'] or not evidence:
        raise ValueError('preserve matched charges and independent prefix evidence')
    observed = evidence['has_local_change'] and evidence['observed_prefix_lift'] >= MIN_EFFECT
    innovation = observed and evidence['residual_lift'] >= MIN_EFFECT
    selected = direct if innovation else terminal
    raw = direct if observed else terminal
    winner = max(terminal['gain'], direct['gain'])
    return dict(family=family, law=law, draw=draw, fitting_charge=terminal['fitting_charge'],
                direct_gain=direct['gain'], terminal_gain=terminal['gain'], residual_choice=selected['arm'],
                observed_choice=raw['arm'], residual_regret=winner-selected['gain'], observed_regret=winner-raw['gain'],
                terminal_regret=winner-terminal['gain'], direct_regret=winner-direct['gain'], **evidence)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = product(study.cues.FAMILIES, REGIMES, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, list(workers.map(evaluate, roster)))
