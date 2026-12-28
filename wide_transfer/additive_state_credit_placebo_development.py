"""Test whether the alignment between state visits and payoff helps reward fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as study


NAMESPACE = 'engineering-additive-state-credit-placebo'
DRAWS = range(2308190, 2308206)
CASES = tuple(product((study.previous.FROST, study.previous.DELTA), ('dynamics', 'objective')))
FITS = 24, 48
ARMS = 'action_only_ridge', 'shuffled_state', 'aligned_state'


def compare(case):
    (family, law), draw = case
    panel = study.previous.disclosed
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    acquire = study.CREDIT.ordinary.credit.protected_scout
    (training, commands, fallback, horizon, _, charges), _ = acquire(
        panel, (family, law, draw), f'{seed}:fitting', count=FITS[-1], with_witness=False)
    (validation, _, _, _, _, _), _ = acquire(
        panel, (family, law, draw), f'{seed}:validation', count=study.VALIDATE, with_witness=False)
    floor = panel.FAMILIES[family].baseline
    span = panel.ceiling(family, law) - floor
    rows = []
    for count in FITS:
        common = dict(family=family, law=law, draw=draw, fit=count, fit_charge=sum(charges[:count]))
        history = training[:count]
        geometry = study.previous.live.select_layout(history, commands, fallback)
        if geometry is None:
            rows.extend(dict(common, arm=arm, identified=False) for arm in ARMS)
            continue
        features = study.Features(geometry, commands, horizon)
        fitted, checked = features.summaries(history), features.summaries(validation)
        if fitted is None or checked is None:
            rows.extend(dict(common, arm=arm, identified=False) for arm in ARMS)
            continue
        state, actions, outcomes = fitted
        future_state, future_actions, measured = checked
        permutation = list(range(len(state)))
        Random(f'{seed}:permutation:{count}').shuffle(permutation)
        state_dimension = state.shape[1]
        fit_matrices = (actions, np.column_stack((state[permutation], actions)), np.column_stack((state, actions)))
        check_matrices = (future_actions, np.column_stack((future_state, future_actions)), np.column_stack((future_state, future_actions)))
        for arm, matrix, forecast in zip(ARMS, fit_matrices, check_matrices, strict=True):
            coefs, intercept = study.fit_dual(matrix, outcomes)
            weights = coefs[state_dimension:] if arm != ARMS[0] else coefs
            policy = study.previous.live.Policy(geometry, weights.reshape(-1, len(commands)), commands, fallback)
            (values,), _ = study.CREDIT.ordinary.gather(panel, family, law, f'{seed}:assessment', (policy,), study.ASSESS,
                                                        'state_credit_placebo_assessment')
            error = float(np.mean((measured - forecast @ coefs - intercept)**2))
            rows.append(dict(common, arm=arm, identified=True, gain=(mean(values)-floor)/span,
                             raw_loss=min(values)<floor, validation_error=error))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    roster = product(CASES, DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, roster) for row in group])
