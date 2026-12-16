"""Forecast the value of protected evidence in the directions altered by local policies."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import protected_history_policy_refinement as study
from wide_transfer.panel import REGIMES


NAMESPACE = 'disclosed-directional-evidence-allocation'
ORIGINAL_NOMINATE = study.nominate
model = study.model


def contrasts(data, features, weights, commands, selected, horizon):
    width = len(commands)
    command_index = {command: index for index, command in enumerate(commands)}
    command_codes = np.eye(width) - 1. / width
    directions = defaultdict(lambda: np.zeros(weights.shape))
    changed = Counter()
    source = []
    for observations, pressed, _ in data:
        state, traces, design = None, features.zero, np.zeros(weights.shape)
        for word, action in zip(observations[:len(pressed)], pressed, strict=True):
            code = features.word(word)
            state = study.readings(state, word)
            basis = features.features(code, traces, model.HISTORY)
            if action in command_index:
                design += np.outer(basis, command_codes[command_index[action]])
            if code != features.unknown:
                incumbent = int(np.argmax(basis @ weights))
                for index, command in enumerate(commands):
                    if index != incumbent:
                        key = state, command
                        directions[key] += np.outer(basis, command_codes[index] - command_codes[incumbent])
                        changed[key] += 1
            traces = features.update(traces, code)
        source.append(design.ravel() / horizon)
    centered = np.asarray(source)
    centered -= centered.mean(axis=0)
    size = weights.size
    normalization = horizon * len(data)
    all_directions = np.asarray([value.ravel() / normalization for value in directions.values()]).reshape(-1, size)
    queried = np.asarray([directions[key].ravel() / normalization for key in selected]).reshape(-1, size)
    decisions = changed.total() / (width - 1)
    mass = sum(changed[key] for key in selected) / max(1, decisions)
    return centered, all_directions, queried, mass


def forecast(data, features, weights, commands, selected, horizon):
    centered, relevant, queried, mass = contrasts(data, features, weights, commands, selected, horizon)
    gram = centered.T @ centered
    precision = gram + model.PENALTY * np.eye(gram.shape[0])
    extra_random = gram * (study.ADDITIONAL / len(data))
    if len(queried):
        correlation = np.eye(len(queried)) + np.ones((len(queried), len(queried)))
        extra_direct = study.SCREEN * queried.T @ np.linalg.solve(correlation, queried)
    else:
        extra_direct = np.zeros_like(gram)

    def remaining(system):
        return float(np.sum(relevant.T * np.linalg.solve(system, relevant.T)))

    baseline, terminal, direct = (remaining(precision + extra) for extra in (0., extra_random, extra_direct))
    return dict(initial_uncertainty=baseline, direct_reduction=baseline-direct, terminal_reduction=baseline-terminal,
                allocation_score=terminal-direct, coverage=mass, candidate_directions=len(relevant),
                protected_comparisons=len(queried))


def evaluate(identity):
    family, law, draw = identity
    horizon = study.prior.PANELS[family].FAMILIES[family].horizon
    evidence = {}

    def measured(data, features, weights, commands):
        selected = ORIGINAL_NOMINATE(data, features, weights, commands)
        evidence.update(forecast(data, features, weights, commands, selected, horizon))
        return selected

    with patch.multiple(study, NAMESPACE=NAMESPACE, nominate=measured):
        rows = {row['arm']: row for row in study.evaluate(identity)}
    terminal, direct = rows[study.TERMINAL], rows[study.DIRECT]
    if any(row['scope'] or row['gain'] is None for row in (terminal, direct)):
        raise ValueError('require both independent protected assessments')
    if terminal['fitting_charge'] != direct['fitting_charge'] or not evidence:
        raise ValueError('the evidence-allocation comparison needs both matched charges and original fitting directions')
    winner = max(terminal['gain'], direct['gain'])
    candidate = direct if evidence['allocation_score'] > 0. else terminal
    coverage = direct if evidence['coverage'] >= .50 else terminal
    return dict(family=family, law=law, draw=draw, fitting_charge=terminal['fitting_charge'],
                direct_gain=direct['gain'], terminal_gain=terminal['gain'], directional_choice=candidate['arm'],
                coverage_choice=coverage['arm'], directional_regret=winner-candidate['gain'],
                coverage_regret=winner-coverage['gain'], direct_regret=winner-direct['gain'],
                terminal_regret=winner-terminal['gain'], **evidence)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = product(study.cues.FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, list(workers.map(evaluate, roster)))
