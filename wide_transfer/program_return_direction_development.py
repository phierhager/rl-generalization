"""Test shared action-position effects as a way to cut protected program fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import frequent_gap_schedule_development as gaps


prior, design = gaps.prior, gaps.prior.design
LEVELS = 2, 4, 8
REGULARIZATION = 2., 4.
NAMESPACE = 'disclosed-action-position-returns'


def features(programs):
    tapes = np.asarray(programs)
    commands = np.unique(tapes)
    effects = (tapes[:, :, None] == commands).reshape(len(programs), -1).astype(float)
    effects -= effects.mean(axis=0)
    return dict(zip(programs, np.column_stack((np.ones(len(programs)), effects)), strict=True))


def ridge_predictors(matrix, values, level):
    bag = matrix.T @ matrix + level * np.eye(matrix.shape[1])
    return np.linalg.solve(bag, matrix.T @ values)


def return_directions(records, basis, context=None):
    matrix = np.asarray([basis[program] for program, _, _ in records])
    values = np.asarray([value for _, _, value in records])
    center = values.mean()
    weights = ridge_predictors(matrix, values-center, REGULARIZATION[0])
    residual = values - center - matrix @ weights
    scopes = {}
    if context is not None:
        memberships = [context(word) for _, word, _ in records]
        for key in set(memberships)-{None}:
            indices = np.asarray([location for location, value in enumerate(memberships) if value == key])
            scopes[key] = ridge_predictors(matrix[indices], residual[indices], REGULARIZATION[1])

    def predict(program, key):
        parameters = weights + scopes[key] if key in scopes else weights
        return float(np.clip(center+basis[program] @ parameters, 0., 1.))

    return predict


def structural_check(folds, basis, offsets, use_lookup):
    errors = []
    for train, test in (folds, folds[::-1]):
        context = gaps.GapContext((word for _, word, _ in train), offsets)
        pooled, lookup = gaps.fit_context(train, context if use_lookup else lambda _: None)
        without = return_directions(train, basis)
        with_context = return_directions(train, basis, context) if context.eligible else without
        check = [(program, context(word), value) for program, word, value in test]
        lookup_error = mean((value-lookup.get((program, key), pooled[program]))**2 for program, key, value in check)
        pooled_error = mean((value-without(program, None))**2 for program, _, value in check)
        context_error = mean((value-with_context(program, key))**2 for program, key, value in check)
        errors.append((lookup_error, pooled_error, context_error))
    threshold = prior.REQUIRED_ERROR_RATIO
    if all(conditional < threshold*min(lookup, pooled) for lookup, pooled, conditional in errors):
        return 'contextual', errors
    if all(pooled < threshold*lookup for lookup, pooled, _ in errors):
        return 'pooled', errors
    return 'unresolved', errors


def predictor_policy(reference, records, basis, offsets, mode):
    context = gaps.GapContext((word for _, word, _ in records), offsets)
    predict = return_directions(records, basis, context if mode == 'contextual' else None)
    incumbent = max(basis, key=lambda plan: (predict(plan, None), plan))
    options = {key: max(basis, key=lambda plan: (predict(plan, key), plan))
               for key in set(context.components.values())} if mode == 'contextual' else {}
    return gaps.GapProgram(incumbent, options, reference.fallback, context)


def assess(family, law, seed, records, basis, offsets, mode):
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        reference = design.reference(world)
        policy = predictor_policy(reference, records, basis, offsets, mode)
        trials = prior.trials_for(world, prior.ASSESS)
        with patch.object(world, 'discovery_scope', True):
            outcomes = trials.gather(prior.DeadlineController(policy), prior.ASSESS, 'independent_return_direction')
        width = design.ceiling(family, law)-world.baseline
        gain = mean((value-world.baseline)/width for _, value in outcomes) if len(outcomes) == prior.ASSESS else None
        return gain, world.spent, not trials.clean, policy.resolved
    finally:
        world.close()


def summary(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    programs, levels, passive_charge, (_, _, offsets) = gaps.matched_fits(family, law, seed, LEVELS)
    basis = features(programs)
    rows = []
    for repeats, fit_charge, folds in levels:
        records = folds[0]+folds[1]
        lookup = gaps.validate_gap(folds, offsets)
        mode, errors = structural_check(folds, basis, offsets, lookup)
        pooled = prior.assessment(family, law, seed, records, 1)
        checked_lookup = gaps.assess(family, law, seed, records, offsets) if lookup else (*pooled, 0, 0)
        structural = (assess(family, law, seed, records, basis, offsets, mode)
                      if mode != 'unresolved' else checked_lookup[:4])
        rows.append(dict(family=family, law=law, draw=draw, repeats=repeats, resets=repeats*len(programs),
                         passive_charge=passive_charge, fitting_charge=fit_charge, retained_gaps=len(offsets)//2,
                         lookup_checked=lookup, structure_mode=mode, pooled_gain=pooled[0], lookup_gain=checked_lookup[0],
                         structural_gain=structural[0], mean_lookup_error=mean(error[0] for error in errors),
                         mean_structural_error=mean(error[1 if mode == 'pooled' else 2] for error in errors),
                         loss=pooled[2] or checked_lookup[2] or structural[2]))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(design.NOMINATIONS, prior.LAWS, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(summary, cases) for row in group])
