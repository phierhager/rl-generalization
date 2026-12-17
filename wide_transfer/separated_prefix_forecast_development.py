"""Separate predictable return levels from policy contrasts in a shared prefix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import common_prefix_report_development as early


DRAWS = range(2310580, 2310588)
SCALAR, COMMON, CALIBRATED, SPLIT = ARMS = (
    'scalar_prefix_adjustment', 'frozen_common_forecast', 'pooled_calibrated_forecast', 'calibrated_forecast_and_contrast',
)
SHRINKAGE = 4
TRAIN = slice(None, early.CALIBRATION)
TEST = slice(early.CALIBRATION, None)


def calibrated_score(returns, contexts, prior):
    residual = returns - prior[contexts]
    supported = np.bincount(contexts, minlength=len(prior))
    offset = np.bincount(contexts, weights=residual, minlength=len(prior))
    return np.clip(prior + (offset + SHRINKAGE * np.mean(residual)) / (supported + SHRINKAGE), 0., 1.)


def slope(response, regressor):
    centered = regressor - np.mean(regressor)
    precision = float(centered @ centered)
    if precision <= 1e-16:
        return 0.
    return float(np.clip((response @ centered) / precision, -2., 2.))


def score(case, panel_ids):
    family, law, draw = case
    panel = import_module(panel_ids[family])
    seed = f'disclosed-shared-prefix-level-and-contrast:{family}:{law}:{draw}'
    reference, candidate, forecast, _, source_cost = early.review.fit_plan(panel, family, law, seed)
    returns, full_cost, short_context, short_cost = early.paired_rollouts(panel, family, law, seed, reference, candidate)
    floor = panel.FAMILIES[family].baseline
    span = panel.ceiling(family, law) - floor
    old_returns, old_frozen, old_prior = early.series(returns[0], reference, forecast, floor, span)
    new_returns, new_frozen, new_prior = early.series(returns[1], candidate, forecast, floor, span)
    old_context, new_context = (np.asarray([visits[0][0] for visits, _ in observations]) for observations in returns)
    old_fit = calibrated_score(old_returns[TRAIN], old_context[TRAIN], old_prior)
    new_fit = calibrated_score(new_returns[TRAIN], new_context[TRAIN], new_prior)
    direct = new_returns - old_returns

    frozen_common = .5 * (old_prior+new_prior)
    pooled = .5 * (old_fit+new_fit)
    frozen_effect = new_prior-old_prior
    split_effect = new_fit-old_fit
    neutral = np.zeros_like(direct)
    controls = (
        (SCALAR, neutral, new_frozen-old_frozen, frozen_effect),
        (COMMON, frozen_common[new_context]-frozen_common[old_context], neutral, None),
        (CALIBRATED, pooled[new_context]-pooled[old_context], neutral, None),
        (SPLIT, pooled[new_context]-pooled[old_context],
         .5 * (split_effect[new_context]+split_effect[old_context]), split_effect),
    )
    rows = []
    for arm, common, contrast, short_table in controls:
        common_scale = slope(direct[TRAIN], common[TRAIN])
        contrast_scale = 0.
        short_variance = 0.
        if short_table is not None:
            contrast_to_common = slope(contrast[TRAIN], common[TRAIN])
            centered_gain = direct[TRAIN] - common_scale*common[TRAIN]
            centered_contrast = contrast[TRAIN] - contrast_to_common*common[TRAIN]
            short_scores = short_table[short_context]
            short_variance = float(np.var(short_scores[TEST], ddof=1))
            contrast_scale = early.weight(np.cov(centered_gain, centered_contrast, ddof=1),
                                         float(np.var(short_scores[TRAIN], ddof=1)), short_cost / full_cost)
            common_scale -= contrast_scale * contrast_to_common
        residual = direct[TEST] - common_scale*common[TEST] - contrast_scale*contrast[TEST]
        error = sqrt(np.var(residual, ddof=1)) + abs(contrast_scale)*sqrt(short_cost*short_variance/full_cost)
        baseline_variance = float(np.var(direct[TEST], ddof=1))
        ratio = error**2 / baseline_variance if baseline_variance > 0. else None
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, source_charge=source_cost,
                         gain=mean(direct[TEST]), full_pair_cost=full_cost, short_pair_cost=short_cost,
                         var_complete=baseline_variance, common_scale=common_scale, contrast_scale=contrast_scale,
                         short_var=short_variance, ratio=ratio,
                         prefix_checks=2 * early.CHECKS))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    factor = early.review.factor
    credit = early.credit
    cases = (*credit.order.CASES, *factor.earlier.ADDITIONAL_CASES)
    panels = {family: credit.panel.__name__ for family, _ in credit.order.CASES}
    panels.update({family: factor.earlier.additional.__name__ for family, _ in factor.earlier.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(score, panel_ids=panels), roster) for row in group])
